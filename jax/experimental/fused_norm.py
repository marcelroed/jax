# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused RMSNorm primitives with exact 1st- and 2nd-order AD.

Provides three first-class JAX primitives and user-facing wrappers:

* :func:`rms_norm` (:data:`rms_norm_p`): RMS normalization with FP32/FP64
  variance accumulation and compact ``rstd`` VJP residuals (avoiding saving
  the full-size normalized tensor ``x_hat``).
* :func:`residual_rms_norm` (:data:`residual_rms_norm_p`): single-pass fused
  ``x_new = x + residual; normed = rms_norm(x_new, weight, eps)`` saving only
  ``(x_new, weight, rstd)`` for backward (eliminating separate ``x`` and
  ``residual`` activation storage).
* :func:`rms_norm_gated` (:data:`rms_norm_gated_p`): single-pass fused
  ``rms_norm(x, weight, eps) * act(gate)`` (``sigmoid`` or ``silu``), supporting
  both matched-shape and flat multi-head gate projections (e.g., ``x: [B, S, N, H]``
  with ``gate: [B, S, N * H]``).

All primitives implement exact analytical ``jvp``, ``transpose``, and ``vmap``
batching rules, supporting 1st-order AD (``grad``, ``jvp``, ``vjp``), 2nd- and
higher-order AD (``jvp(grad)``, ``grad(grad)``, ``grad(jvp)``, ``hessian`` —
critical for Test-Time Training / meta-gradients), and arbitrary nested
``vmap`` over both shared and per-example weights.
"""

from __future__ import annotations

from typing import Any

import jax
from jax._src import core
from jax._src import dtypes
from jax._src import lax
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.typing import Array, ArrayLike, DTypeLike
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np

__all__ = [
    "rms_norm",
    "residual_rms_norm",
    "rms_norm_gated",
    "rms_norm_p",
    "residual_rms_norm_p",
    "rms_norm_gated_p",
]

rms_norm_p = core.Primitive("rms_norm")
rms_norm_p.multiple_results = True

_rms_norm_jvp_p = core.Primitive("rms_norm_jvp")
_rms_norm_jvp_p.multiple_results = True

residual_rms_norm_p = core.Primitive("residual_rms_norm")
residual_rms_norm_p.multiple_results = True

rms_norm_gated_p = core.Primitive("rms_norm_gated")
rms_norm_gated_p.multiple_results = True

_rms_norm_gated_jvp_p = core.Primitive("rms_norm_gated_jvp")
_rms_norm_gated_jvp_p.multiple_results = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_acc_dtype(
    x_dtype: Any, accumulate_dtype: DTypeLike | None
) -> np.dtype:
  if accumulate_dtype is not None:
    return np.dtype(dtypes.canonicalize_dtype(accumulate_dtype))
  return np.dtype(dtypes.promote_types(x_dtype, np.float32))


def _reduce_to_shape(grad_arr: Array, target_shape: tuple[int, ...]) -> Array:
  """Reduces ``grad_arr`` along broadcasted leading/unit axes to ``target_shape``."""
  ndim_diff = grad_arr.ndim - len(target_shape)
  lead_axes = tuple(range(ndim_diff))
  unit_axes = tuple(
      i + ndim_diff
      for i, s in enumerate(target_shape)
      if s == 1 and grad_arr.shape[i + ndim_diff] != 1
  )
  reduce_axes = lead_axes + unit_axes
  if not reduce_axes:
    return grad_arr
  out = jnp.sum(grad_arr, axis=reduce_axes)
  return out.reshape(target_shape)


def _batch_size(args: tuple[Any, ...], bdims: tuple[int | None, ...]) -> int:
  for a, bd in zip(args, bdims):
    if bd is not None:
      return a.shape[bd]
  raise AssertionError("Expected at least one batched argument")


def _align_leading(arr: Array, bdim: int | None, m: int) -> Array:
  if bdim is None:
    return jnp.broadcast_to(arr[None, ...], (m,) + arr.shape)
  return batching.moveaxis(arr, bdim, 0)


def _align_weight(w: Array, bw: int | None, m: int, x_m_ndim: int) -> Array:
  """Aligns weight for vmap: shared weights stay right-aligned with zero copy."""
  if bw is None:
    return w
  w_m = batching.moveaxis(w, bw, 0)
  pad_ones = x_m_ndim - w_m.ndim
  if pad_ones > 0:
    w_m = w_m.reshape((m,) + (1,) * pad_ones + w_m.shape[1:])
  return w_m


def _gate_act_and_deriv(
    gf: Array, gate_fn: str
) -> tuple[Array, Array]:
  s = jnn.sigmoid(gf)
  if gate_fn == "sigmoid":
    return s, s * (jnp.asarray(1.0, dtype=gf.dtype) - s)
  if gate_fn == "silu":
    one = jnp.asarray(1.0, dtype=gf.dtype)
    return gf * s, s * (one + gf * (one - s))
  raise ValueError(f"Unsupported gate_fn={gate_fn!r}; expected 'sigmoid' or 'silu'")


def _gate_act(gf: Array, gate_fn: str) -> Array:
  if gate_fn == "sigmoid":
    return jnn.sigmoid(gf)
  if gate_fn == "silu":
    return jnn.silu(gf)
  raise ValueError(f"Unsupported gate_fn={gate_fn!r}; expected 'sigmoid' or 'silu'")


def _instantiate_tangents(primals, tangents):
  return tuple(
      jnp.zeros_like(p) if type(t) is ad.Zero else t
      for p, t in zip(primals, tangents)
  )


# ---------------------------------------------------------------------------
# 1. rms_norm_p and _rms_norm_jvp_p
# ---------------------------------------------------------------------------


def _rms_norm_impl(
    *operands: Array,
    has_weight: bool,
    eps: float,
    acc_dtype: np.dtype,
) -> tuple[Array, Array]:
  x = operands[0]
  w = operands[1] if has_weight else None
  xf = x.astype(acc_dtype)
  eps_val = jnp.asarray(eps, dtype=acc_dtype)
  ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
  rstd = lax.rsqrt(ms + eps_val)
  yf = xf * rstd
  if w is not None:
    yf = yf * w.astype(acc_dtype)
  return yf.astype(x.dtype), rstd


def _rms_norm_abstract_eval(
    *avals,
    has_weight: bool,
    eps: float,
    acc_dtype: np.dtype,
):
  del has_weight, eps
  x_aval = avals[0]
  rstd_aval = core.ShapedArray(x_aval.shape[:-1] + (1,), acc_dtype)
  return core.ShapedArray(x_aval.shape, x_aval.dtype), rstd_aval


def _rms_norm_jvp(primals, tangents, **params):
  has_weight = params["has_weight"]
  x = primals[0]
  w = primals[1] if has_weight else None
  dx = tangents[0]
  dw = tangents[1] if has_weight else ad.Zero(None)

  y, rstd = rms_norm_p.bind(*primals, **params)

  has_dx = type(dx) is not ad.Zero
  has_dw = has_weight and (type(dw) is not ad.Zero)
  if not (has_dx or has_dw):
    return (y, rstd), (
        ad.Zero.from_primal_value(y),
        ad.Zero.from_primal_value(rstd),
    )

  args = [x]
  if has_weight:
    args.append(w)
  args.append(rstd)
  if has_dx:
    args.append(dx)
  if has_dw:
    args.append(dw)
  dy, drstd = _rms_norm_jvp_p.bind(
      *args,
      has_dx=has_dx,
      has_dw=has_dw,
      **params,
  )
  return (y, rstd), (dy, drstd)


def _rms_norm_batching(batched_args, batch_dims, **params):
  has_weight = params["has_weight"]
  m = _batch_size(batched_args, batch_dims)
  x_m = _align_leading(batched_args[0], batch_dims[0], m)
  if has_weight:
    w_m = _align_weight(batched_args[1], batch_dims[1], m, x_m.ndim)
    out = rms_norm_p.bind(x_m, w_m, **params)
  else:
    out = rms_norm_p.bind(x_m, **params)
  return out, (0, 0)


def _unpack_rms_jvp_args(
    args: tuple[Any, ...],
    *,
    has_weight: bool,
    has_dx: bool,
    has_dw: bool,
):
  idx = 0
  x = args[idx]
  idx += 1
  w = args[idx] if has_weight else None
  if has_weight:
    idx += 1
  rstd = args[idx]
  idx += 1
  dx = args[idx] if has_dx else None
  if has_dx:
    idx += 1
  dw = args[idx] if has_dw else None
  return x, w, rstd, dx, dw


def _rms_norm_jvp_impl(
    *args: Array,
    has_weight: bool,
    has_dx: bool,
    has_dw: bool,
    eps: float,
    acc_dtype: np.dtype,
) -> tuple[Array, Array]:
  del eps
  x, w, rstd, dx, dw = _unpack_rms_jvp_args(
      args, has_weight=has_weight, has_dx=has_dx, has_dw=has_dw
  )
  xf = x.astype(acc_dtype)
  x_hat = xf * rstd
  dy_f = None
  if dx is not None:
    dxf = dx.astype(acc_dtype)
    c = jnp.mean(x_hat * dxf, axis=-1, keepdims=True)
    drstd = -(rstd * rstd) * c
    dx_hat = rstd * (dxf - x_hat * c)
    dy_f = dx_hat * w.astype(acc_dtype) if w is not None else dx_hat
  else:
    drstd = jnp.zeros_like(rstd)
  if dw is not None:
    term_w = x_hat * dw.astype(acc_dtype)
    dy_f = term_w if dy_f is None else (dy_f + term_w)
  assert dy_f is not None
  return dy_f.astype(x.dtype), drstd


def _rms_norm_jvp_abstract_eval(
    *avals,
    has_weight: bool,
    has_dx: bool,
    has_dw: bool,
    eps: float,
    acc_dtype: np.dtype,
):
  del has_weight, has_dx, has_dw, eps
  x_aval = avals[0]
  rstd_aval = core.ShapedArray(x_aval.shape[:-1] + (1,), acc_dtype)
  return core.ShapedArray(x_aval.shape, x_aval.dtype), rstd_aval


def _rms_norm_jvp_jvp(primals, tangents, **params):
  inst_tans = _instantiate_tangents(primals, tangents)
  return jax.jvp(
      lambda *a: _rms_norm_jvp_impl(*a, **params), primals, inst_tans
  )


def _rms_norm_jvp_transpose(cts, *args, **params):
  has_weight = params["has_weight"]
  has_dx = params["has_dx"]
  has_dw = params["has_dw"]
  acc_dtype = params["acc_dtype"]
  ct_y, ct_rstd = cts
  x, w, rstd, dx, dw = _unpack_rms_jvp_args(
      args, has_weight=has_weight, has_dx=has_dx, has_dw=has_dw
  )

  has_ct_y = type(ct_y) is not ad.Zero
  has_ct_r = type(ct_rstd) is not ad.Zero

  res: list[Any] = [None]  # x (primal)
  if has_weight:
    res.append(None)  # w (primal)
  res.append(None)  # rstd (primal)

  if not (has_ct_y or has_ct_r):
    if has_dx:
      res.append(ad.Zero(dx.aval))
    if has_dw:
      res.append(ad.Zero(dw.aval))
    return tuple(res)

  xf = x.astype(acc_dtype)
  x_hat = xf * rstd

  if has_dx:
    ct_dxf = None
    if has_ct_y:
      g = ct_y.astype(acc_dtype)
      if w is not None:
        g = g * w.astype(acc_dtype)
      c = jnp.mean(g * x_hat, axis=-1, keepdims=True)
      ct_dxf = rstd * (g - x_hat * c)
    if has_ct_r:
      inv_d = jnp.asarray(1.0 / x.shape[-1], dtype=acc_dtype)
      term_r = (-(rstd * rstd) * ct_rstd * inv_d) * x_hat
      ct_dxf = term_r if ct_dxf is None else (ct_dxf + term_r)
    assert ct_dxf is not None
    res.append(ct_dxf.astype(dx.aval.dtype))

  if has_dw:
    if has_ct_y:
      ct_dw_full = ct_y.astype(acc_dtype) * x_hat
      ct_dw = _reduce_to_shape(ct_dw_full, dw.aval.shape).astype(dw.aval.dtype)
      res.append(ct_dw)
    else:
      res.append(ad.Zero(dw.aval))

  return tuple(res)


def _rms_norm_jvp_batching(batched_args, batch_dims, **params):
  has_weight = params["has_weight"]
  has_dx = params["has_dx"]
  has_dw = params["has_dw"]
  m = _batch_size(batched_args, batch_dims)
  x, w, rstd, dx, dw = _unpack_rms_jvp_args(
      batched_args, has_weight=has_weight, has_dx=has_dx, has_dw=has_dw
  )
  bx, bw, br, bdx, bdw = _unpack_rms_jvp_args(
      batch_dims, has_weight=has_weight, has_dx=has_dx, has_dw=has_dw
  )
  x_m = _align_leading(x, bx, m)
  r_m = _align_leading(rstd, br, m)
  new_args = [x_m]
  if has_weight:
    new_args.append(_align_weight(w, bw, m, x_m.ndim))
  new_args.append(r_m)
  if has_dx:
    new_args.append(_align_leading(dx, bdx, m))
  if has_dw:
    new_args.append(_align_weight(dw, bdw, m, x_m.ndim))
  return _rms_norm_jvp_p.bind(*new_args, **params), (0, 0)


rms_norm_p.def_impl(_rms_norm_impl)
rms_norm_p.def_abstract_eval(_rms_norm_abstract_eval)
mlir.register_lowering(
    rms_norm_p, mlir.lower_fun(_rms_norm_impl, multiple_results=True)
)
ad.primitive_jvps[rms_norm_p] = _rms_norm_jvp
batching.primitive_batchers[rms_norm_p] = _rms_norm_batching

_rms_norm_jvp_p.def_impl(_rms_norm_jvp_impl)
_rms_norm_jvp_p.def_abstract_eval(_rms_norm_jvp_abstract_eval)
mlir.register_lowering(
    _rms_norm_jvp_p, mlir.lower_fun(_rms_norm_jvp_impl, multiple_results=True)
)
ad.primitive_jvps[_rms_norm_jvp_p] = _rms_norm_jvp_jvp
ad.primitive_transposes[_rms_norm_jvp_p] = _rms_norm_jvp_transpose
batching.primitive_batchers[_rms_norm_jvp_p] = _rms_norm_jvp_batching


# ---------------------------------------------------------------------------
# 2. residual_rms_norm_p
# ---------------------------------------------------------------------------


def _residual_rms_norm_impl(
    *operands: Array,
    has_weight: bool,
    eps: float,
    acc_dtype: np.dtype,
) -> tuple[Array, Array, Array]:
  x, residual = operands[0], operands[1]
  w = operands[2] if has_weight else None
  x_new = (x.astype(acc_dtype) + residual.astype(acc_dtype)).astype(x.dtype)
  xn_f = x_new.astype(acc_dtype)
  eps_val = jnp.asarray(eps, dtype=acc_dtype)
  ms = jnp.mean(xn_f * xn_f, axis=-1, keepdims=True)
  rstd = lax.rsqrt(ms + eps_val)
  yf = xn_f * rstd
  if w is not None:
    yf = yf * w.astype(acc_dtype)
  return x_new, yf.astype(x.dtype), rstd


def _residual_rms_norm_abstract_eval(
    *avals,
    has_weight: bool,
    eps: float,
    acc_dtype: np.dtype,
):
  del has_weight, eps
  x_aval = avals[0]
  out_aval = core.ShapedArray(x_aval.shape, x_aval.dtype)
  rstd_aval = core.ShapedArray(x_aval.shape[:-1] + (1,), acc_dtype)
  return out_aval, out_aval, rstd_aval


def _residual_rms_norm_jvp(primals, tangents, **params):
  has_weight = params["has_weight"]
  w = primals[2] if has_weight else None
  dx, dres = tangents[0], tangents[1]
  dw = tangents[2] if has_weight else ad.Zero(None)

  x_new, normed, rstd = residual_rms_norm_p.bind(*primals, **params)

  dx_zero = type(dx) is ad.Zero
  dres_zero = type(dres) is ad.Zero
  if dx_zero and dres_zero:
    dx_new = ad.Zero.from_primal_value(x_new)
  elif dx_zero:
    dx_new = dres
  elif dres_zero:
    dx_new = dx
  else:
    dx_new = dx + dres

  has_dx_new = type(dx_new) is not ad.Zero
  has_dw = has_weight and (type(dw) is not ad.Zero)
  if not (has_dx_new or has_dw):
    return (x_new, normed, rstd), (
        dx_new,
        ad.Zero.from_primal_value(normed),
        ad.Zero.from_primal_value(rstd),
    )

  args = [x_new]
  if has_weight:
    args.append(w)
  args.append(rstd)
  if has_dx_new:
    args.append(dx_new)
  if has_dw:
    args.append(dw)
  dnormed, drstd = _rms_norm_jvp_p.bind(
      *args,
      has_dx=has_dx_new,
      has_dw=has_dw,
      **params,
  )
  return (x_new, normed, rstd), (dx_new, dnormed, drstd)


def _residual_rms_norm_batching(batched_args, batch_dims, **params):
  has_weight = params["has_weight"]
  m = _batch_size(batched_args, batch_dims)
  x_m = _align_leading(batched_args[0], batch_dims[0], m)
  r_m = _align_leading(batched_args[1], batch_dims[1], m)
  if has_weight:
    w_m = _align_weight(batched_args[2], batch_dims[2], m, x_m.ndim)
    out = residual_rms_norm_p.bind(x_m, r_m, w_m, **params)
  else:
    out = residual_rms_norm_p.bind(x_m, r_m, **params)
  return out, (0, 0, 0)


residual_rms_norm_p.def_impl(_residual_rms_norm_impl)
residual_rms_norm_p.def_abstract_eval(_residual_rms_norm_abstract_eval)
mlir.register_lowering(
    residual_rms_norm_p,
    mlir.lower_fun(_residual_rms_norm_impl, multiple_results=True),
)
ad.primitive_jvps[residual_rms_norm_p] = _residual_rms_norm_jvp
batching.primitive_batchers[residual_rms_norm_p] = _residual_rms_norm_batching


# ---------------------------------------------------------------------------
# 3. rms_norm_gated_p and _rms_norm_gated_jvp_p
# ---------------------------------------------------------------------------


def _rms_norm_gated_impl(
    *operands: Array,
    has_weight: bool,
    eps: float,
    gate_fn: str,
    acc_dtype: np.dtype,
) -> tuple[Array, Array]:
  x, gate = operands[0], operands[1]
  w = operands[2] if has_weight else None
  xf = x.astype(acc_dtype)
  eps_val = jnp.asarray(eps, dtype=acc_dtype)
  ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
  rstd = lax.rsqrt(ms + eps_val)
  normed_f = xf * rstd
  if w is not None:
    normed_f = normed_f * w.astype(acc_dtype)
  g_act = _gate_act(gate.astype(acc_dtype), gate_fn)
  return (normed_f * g_act).astype(x.dtype), rstd


def _rms_norm_gated_abstract_eval(
    *avals,
    has_weight: bool,
    eps: float,
    gate_fn: str,
    acc_dtype: np.dtype,
):
  del has_weight, eps, gate_fn
  x_aval = avals[0]
  rstd_aval = core.ShapedArray(x_aval.shape[:-1] + (1,), acc_dtype)
  return core.ShapedArray(x_aval.shape, x_aval.dtype), rstd_aval


def _rms_norm_gated_jvp(primals, tangents, **params):
  has_weight = params["has_weight"]
  x, gate = primals[0], primals[1]
  w = primals[2] if has_weight else None
  dx, dg = tangents[0], tangents[1]
  dw = tangents[2] if has_weight else ad.Zero(None)

  y, rstd = rms_norm_gated_p.bind(*primals, **params)

  has_dx = type(dx) is not ad.Zero
  has_dg = type(dg) is not ad.Zero
  has_dw = has_weight and (type(dw) is not ad.Zero)
  if not (has_dx or has_dg or has_dw):
    return (y, rstd), (
        ad.Zero.from_primal_value(y),
        ad.Zero.from_primal_value(rstd),
    )

  args = [x, gate]
  if has_weight:
    args.append(w)
  args.append(rstd)
  if has_dx:
    args.append(dx)
  if has_dg:
    args.append(dg)
  if has_dw:
    args.append(dw)
  dy, drstd = _rms_norm_gated_jvp_p.bind(
      *args,
      has_dx=has_dx,
      has_dg=has_dg,
      has_dw=has_dw,
      **params,
  )
  return (y, rstd), (dy, drstd)


def _rms_norm_gated_batching(batched_args, batch_dims, **params):
  has_weight = params["has_weight"]
  m = _batch_size(batched_args, batch_dims)
  x_m = _align_leading(batched_args[0], batch_dims[0], m)
  g_m = _align_leading(batched_args[1], batch_dims[1], m)
  if has_weight:
    w_m = _align_weight(batched_args[2], batch_dims[2], m, x_m.ndim)
    out = rms_norm_gated_p.bind(x_m, g_m, w_m, **params)
  else:
    out = rms_norm_gated_p.bind(x_m, g_m, **params)
  return out, (0, 0)


def _unpack_gated_jvp_args(
    args: tuple[Any, ...],
    *,
    has_weight: bool,
    has_dx: bool,
    has_dg: bool,
    has_dw: bool,
):
  idx = 0
  x = args[idx]
  idx += 1
  gate = args[idx]
  idx += 1
  w = args[idx] if has_weight else None
  if has_weight:
    idx += 1
  rstd = args[idx]
  idx += 1
  dx = args[idx] if has_dx else None
  if has_dx:
    idx += 1
  dg = args[idx] if has_dg else None
  if has_dg:
    idx += 1
  dw = args[idx] if has_dw else None
  return x, gate, w, rstd, dx, dg, dw


def _rms_norm_gated_jvp_impl(
    *args: Array,
    has_weight: bool,
    has_dx: bool,
    has_dg: bool,
    has_dw: bool,
    eps: float,
    gate_fn: str,
    acc_dtype: np.dtype,
) -> tuple[Array, Array]:
  del eps
  x, gate, w, rstd, dx, dg, dw = _unpack_gated_jvp_args(
      args,
      has_weight=has_weight,
      has_dx=has_dx,
      has_dg=has_dg,
      has_dw=has_dw,
  )
  xf = x.astype(acc_dtype)
  x_hat = xf * rstd
  wf = w.astype(acc_dtype) if w is not None else None
  normed_f = x_hat * wf if wf is not None else x_hat
  gf = gate.astype(acc_dtype)
  g_act, g_prime = _gate_act_and_deriv(gf, gate_fn)

  dnormed_f = None
  if dx is not None:
    dxf = dx.astype(acc_dtype)
    c = jnp.mean(x_hat * dxf, axis=-1, keepdims=True)
    drstd = -(rstd * rstd) * c
    dx_hat = rstd * (dxf - x_hat * c)
    dnormed_f = dx_hat * wf if wf is not None else dx_hat
  else:
    drstd = jnp.zeros_like(rstd)
  if dw is not None:
    term_w = x_hat * dw.astype(acc_dtype)
    dnormed_f = term_w if dnormed_f is None else (dnormed_f + term_w)

  dy_f = dnormed_f * g_act if dnormed_f is not None else None
  if dg is not None:
    term_g = normed_f * g_prime * dg.astype(acc_dtype)
    dy_f = term_g if dy_f is None else (dy_f + term_g)
  assert dy_f is not None
  return dy_f.astype(x.dtype), drstd


def _rms_norm_gated_jvp_abstract_eval(
    *avals,
    has_weight: bool,
    has_dx: bool,
    has_dg: bool,
    has_dw: bool,
    eps: float,
    gate_fn: str,
    acc_dtype: np.dtype,
):
  del has_weight, has_dx, has_dg, has_dw, eps, gate_fn
  x_aval = avals[0]
  rstd_aval = core.ShapedArray(x_aval.shape[:-1] + (1,), acc_dtype)
  return core.ShapedArray(x_aval.shape, x_aval.dtype), rstd_aval


def _rms_norm_gated_jvp_jvp(primals, tangents, **params):
  inst_tans = _instantiate_tangents(primals, tangents)
  return jax.jvp(
      lambda *a: _rms_norm_gated_jvp_impl(*a, **params), primals, inst_tans
  )


def _rms_norm_gated_jvp_transpose(cts, *args, **params):
  has_weight = params["has_weight"]
  has_dx = params["has_dx"]
  has_dg = params["has_dg"]
  has_dw = params["has_dw"]
  gate_fn = params["gate_fn"]
  acc_dtype = params["acc_dtype"]
  ct_y, ct_rstd = cts
  x, gate, w, rstd, dx, dg, dw = _unpack_gated_jvp_args(
      args,
      has_weight=has_weight,
      has_dx=has_dx,
      has_dg=has_dg,
      has_dw=has_dw,
  )

  has_ct_y = type(ct_y) is not ad.Zero
  has_ct_r = type(ct_rstd) is not ad.Zero

  res: list[Any] = [None, None]  # x, gate
  if has_weight:
    res.append(None)  # w
  res.append(None)  # rstd

  if not (has_ct_y or has_ct_r):
    if has_dx:
      res.append(ad.Zero(dx.aval))
    if has_dg:
      res.append(ad.Zero(dg.aval))
    if has_dw:
      res.append(ad.Zero(dw.aval))
    return tuple(res)

  xf = x.astype(acc_dtype)
  x_hat = xf * rstd
  wf = w.astype(acc_dtype) if w is not None else None
  gf = gate.astype(acc_dtype)
  g_act, g_prime = _gate_act_and_deriv(gf, gate_fn)
  ct_y_f = ct_y.astype(acc_dtype) if has_ct_y else None
  ct_normed_f = ct_y_f * g_act if ct_y_f is not None else None

  if has_dx:
    ct_dxf = None
    if ct_normed_f is not None:
      g_vec = ct_normed_f * wf if wf is not None else ct_normed_f
      c = jnp.mean(g_vec * x_hat, axis=-1, keepdims=True)
      ct_dxf = rstd * (g_vec - x_hat * c)
    if has_ct_r:
      inv_d = jnp.asarray(1.0 / x.shape[-1], dtype=acc_dtype)
      term_r = (-(rstd * rstd) * ct_rstd * inv_d) * x_hat
      ct_dxf = term_r if ct_dxf is None else (ct_dxf + term_r)
    assert ct_dxf is not None
    res.append(ct_dxf.astype(dx.aval.dtype))

  if has_dg:
    if ct_y_f is not None:
      normed_f = x_hat * wf if wf is not None else x_hat
      ct_dg = (ct_y_f * normed_f * g_prime).astype(dg.aval.dtype)
      res.append(ct_dg)
    else:
      res.append(ad.Zero(dg.aval))

  if has_dw:
    if ct_normed_f is not None:
      ct_dw_full = ct_normed_f * x_hat
      ct_dw = _reduce_to_shape(ct_dw_full, dw.aval.shape).astype(dw.aval.dtype)
      res.append(ct_dw)
    else:
      res.append(ad.Zero(dw.aval))

  return tuple(res)


def _rms_norm_gated_jvp_batching(batched_args, batch_dims, **params):
  has_weight = params["has_weight"]
  has_dx = params["has_dx"]
  has_dg = params["has_dg"]
  has_dw = params["has_dw"]
  m = _batch_size(batched_args, batch_dims)
  x, gate, w, rstd, dx, dg, dw = _unpack_gated_jvp_args(
      batched_args,
      has_weight=has_weight,
      has_dx=has_dx,
      has_dg=has_dg,
      has_dw=has_dw,
  )
  bx, bg, bw, br, bdx, bdg, bdw = _unpack_gated_jvp_args(
      batch_dims,
      has_weight=has_weight,
      has_dx=has_dx,
      has_dg=has_dg,
      has_dw=has_dw,
  )
  x_m = _align_leading(x, bx, m)
  g_m = _align_leading(gate, bg, m)
  r_m = _align_leading(rstd, br, m)
  new_args = [x_m, g_m]
  if has_weight:
    new_args.append(_align_weight(w, bw, m, x_m.ndim))
  new_args.append(r_m)
  if has_dx:
    new_args.append(_align_leading(dx, bdx, m))
  if has_dg:
    new_args.append(_align_leading(dg, bdg, m))
  if has_dw:
    new_args.append(_align_weight(dw, bdw, m, x_m.ndim))
  return _rms_norm_gated_jvp_p.bind(*new_args, **params), (0, 0)


rms_norm_gated_p.def_impl(_rms_norm_gated_impl)
rms_norm_gated_p.def_abstract_eval(_rms_norm_gated_abstract_eval)
mlir.register_lowering(
    rms_norm_gated_p,
    mlir.lower_fun(_rms_norm_gated_impl, multiple_results=True),
)
ad.primitive_jvps[rms_norm_gated_p] = _rms_norm_gated_jvp
batching.primitive_batchers[rms_norm_gated_p] = _rms_norm_gated_batching

_rms_norm_gated_jvp_p.def_impl(_rms_norm_gated_jvp_impl)
_rms_norm_gated_jvp_p.def_abstract_eval(_rms_norm_gated_jvp_abstract_eval)
mlir.register_lowering(
    _rms_norm_gated_jvp_p,
    mlir.lower_fun(_rms_norm_gated_jvp_impl, multiple_results=True),
)
ad.primitive_jvps[_rms_norm_gated_jvp_p] = _rms_norm_gated_jvp_jvp
ad.primitive_transposes[_rms_norm_gated_jvp_p] = _rms_norm_gated_jvp_transpose
batching.primitive_batchers[_rms_norm_gated_jvp_p] = (
    _rms_norm_gated_jvp_batching
)


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------


def _validate_x_and_weight(
    x: ArrayLike, weight: ArrayLike | None, op_name: str
) -> tuple[Array, Array | None]:
  x_arr = jnp.asarray(x)
  if x_arr.ndim < 1:
    raise ValueError(f"{op_name} requires x.ndim >= 1, got {x_arr.shape}")
  if x_arr.shape[-1] <= 0:
    raise ValueError(
        f"{op_name} requires non-empty feature dimension, got {x_arr.shape}"
    )
  if weight is None:
    return x_arr, None
  w_arr = jnp.asarray(weight)
  if w_arr.ndim != 1 or w_arr.shape[0] != x_arr.shape[-1]:
    raise ValueError(
        f"{op_name} weight must have shape ({x_arr.shape[-1]},), "
        f"got {w_arr.shape}"
    )
  return x_arr, w_arr


def rms_norm(
    x: ArrayLike,
    weight: ArrayLike | None = None,
    eps: float = 1e-6,
    *,
    return_rstd: bool = False,
    accumulate_dtype: DTypeLike | None = None,
) -> Array | tuple[Array, Array]:
  """Root Mean Square normalization with compact VJP residuals and 2nd-order AD.

  Computes ``(x / sqrt(mean(x**2, axis=-1, keepdims=True) + eps)) * weight``
  with variance accumulated in ``float32`` (or ``float64`` for ``float64``
  inputs). Only ``(x, weight, rstd)`` are retained for backward.
  """
  x_arr, w_arr = _validate_x_and_weight(x, weight, "rms_norm")
  acc = _resolve_acc_dtype(x_arr.dtype, accumulate_dtype)
  operands = (x_arr, w_arr) if w_arr is not None else (x_arr,)
  y, rstd = rms_norm_p.bind(
      *operands,
      has_weight=w_arr is not None,
      eps=float(eps),
      acc_dtype=acc,
  )
  return (y, rstd) if return_rstd else y


def residual_rms_norm(
    x: ArrayLike,
    residual: ArrayLike,
    weight: ArrayLike | None = None,
    eps: float = 1e-6,
    *,
    return_rstd: bool = False,
    accumulate_dtype: DTypeLike | None = None,
) -> tuple[Array, Array] | tuple[Array, Array, Array]:
  """Fused ``x_new = x + residual`` and ``normed = rms_norm(x_new, weight, eps)``.

  Retains only ``(x_new, weight, rstd)`` for backward (saving 50% activation
  memory compared to storing ``x`` and ``residual`` separately) and supports
  exact 1st- and 2nd-order AD as well as ``vmap``.
  """
  x_arr, w_arr = _validate_x_and_weight(x, weight, "residual_rms_norm")
  res_arr = jnp.asarray(residual)
  if res_arr.shape != x_arr.shape:
    raise ValueError(
        f"residual_rms_norm requires x.shape == residual.shape, got "
        f"{x_arr.shape} vs {res_arr.shape}"
    )
  acc = _resolve_acc_dtype(x_arr.dtype, accumulate_dtype)
  operands = (
      (x_arr, res_arr, w_arr) if w_arr is not None else (x_arr, res_arr)
  )
  x_new, normed, rstd = residual_rms_norm_p.bind(
      *operands,
      has_weight=w_arr is not None,
      eps=float(eps),
      acc_dtype=acc,
  )
  return (x_new, normed, rstd) if return_rstd else (x_new, normed)


def rms_norm_gated(
    x: ArrayLike,
    gate: ArrayLike,
    weight: ArrayLike | None = None,
    eps: float = 1e-6,
    *,
    gate_fn: str = "sigmoid",
    return_rstd: bool = False,
    accumulate_dtype: DTypeLike | None = None,
) -> Array | tuple[Array, Array]:
  """Fused ``rms_norm(x, weight, eps) * act(gate)`` with exact 1st- & 2nd-order AD.

  Supports ``gate_fn`` in ``("sigmoid", "silu")``. ``gate`` may either match
  ``x.shape`` directly or be flattened over the last two axes of ``x``
  (e.g., ``x: [B, S, N, H]`` with ``gate: [B, S, N * H]``).
  """
  if gate_fn not in ("sigmoid", "silu"):
    raise ValueError(
        f"rms_norm_gated requires gate_fn in ('sigmoid', 'silu'), got {gate_fn!r}"
    )
  x_arr, w_arr = _validate_x_and_weight(x, weight, "rms_norm_gated")
  g_arr = jnp.asarray(gate)
  if g_arr.shape != x_arr.shape:
    if (
        x_arr.ndim >= 2
        and g_arr.shape == x_arr.shape[:-2] + (x_arr.shape[-2] * x_arr.shape[-1],)
    ):
      g_arr = g_arr.reshape(x_arr.shape)
    else:
      raise ValueError(
          f"rms_norm_gated gate shape {g_arr.shape} is incompatible with "
          f"x shape {x_arr.shape}"
      )
  acc = _resolve_acc_dtype(x_arr.dtype, accumulate_dtype)
  operands = (x_arr, g_arr, w_arr) if w_arr is not None else (x_arr, g_arr)
  y, rstd = rms_norm_gated_p.bind(
      *operands,
      has_weight=w_arr is not None,
      eps=float(eps),
      gate_fn=gate_fn,
      acc_dtype=acc,
  )
  return (y, rstd) if return_rstd else y

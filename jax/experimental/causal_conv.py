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

"""Causal 1D depthwise convolution primitive with zero-concat halo and segment masking.

Provides :func:`causal_depthwise_conv1d`, a first-class JAX primitive for
causal short convolutions with optional streaming history halo (``prev_x``)
and packed-sequence segment masking (``segment_ids``, ``prev_seg``).

Unlike naive reference implementations that prepend ``prev_x`` via
``jnp.concatenate([prev_x, x], axis=-2)`` (forcing a full-sequence HBM copy),
this primitive lowers directly to a zero-concatenation causal stencil using
fusable slice/pad/select ops, and defines exact analytical JVP, transpose, and
``vmap`` batching rules supporting arbitrary-order autodiff (``grad``,
``jvp``, ``vjp``, ``grad(grad)``, ``jvp(grad)``, ``hessian``) and nested
``vmap``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from jax._src import core
from jax._src import dtypes
from jax._src import lax
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.typing import Array, ArrayLike, DTypeLike
import jax.numpy as jnp


causal_depthwise_conv1d_p = core.Primitive("causal_depthwise_conv1d")


def _unpack_operands(
    operands: tuple[Any, ...],
    *,
    has_prev_x: bool,
    has_seg: bool,
    has_prev_seg: bool,
) -> tuple[Any, Any, Any, Any, Any]:
  idx = 2
  x, weight = operands[0], operands[1]
  prev_x = operands[idx] if has_prev_x else None
  if has_prev_x:
    idx += 1
  seg = operands[idx] if has_seg else None
  if has_seg:
    idx += 1
  prev_seg = operands[idx] if has_prev_seg else None
  return x, weight, prev_x, seg, prev_seg


def _pack_operands(x, weight, prev_x, seg, prev_seg) -> tuple[Any, ...]:
  ops = [x, weight]
  if prev_x is not None:
    ops.append(prev_x)
  if seg is not None:
    ops.append(seg)
  if prev_seg is not None:
    ops.append(prev_seg)
  return tuple(ops)


def _weight_for_lag(weight_acc: Array, lag: int, per_batch_weight: bool) -> Array:
  if per_batch_weight:
    # weight_acc: [B, W, C] -> [B, 1, C]
    return weight_acc[:, lag : lag + 1, :]
  # weight_acc: [W, C] -> [1, 1, C]
  return weight_acc[lag : lag + 1, :][None, :, :]


def _shifted_x_for_lag(
    x_acc: Array,
    prev_x_acc: Array | None,
    seg: Array | None,
    prev_seg: Array | None,
    lag: int,
    seq_len: int,
    w1: int,
) -> Array:
  """Returns x[b, t - lag, c] masked across segment boundaries without concat."""
  if lag == 0:
    return x_acc
  zero = jnp.asarray(0, dtype=x_acc.dtype)
  body_len = max(seq_len - lag, 0)
  if body_len > 0:
    x_body = lax.pad(
        x_acc[:, :body_len, :],
        zero,
        ((0, 0, 0), (lag, 0, 0), (0, 0, 0)),
    )
  else:
    x_body = jnp.zeros_like(x_acc)

  t_idx = lax.iota(np.int32, seq_len)
  in_body = t_idx >= lag  # [S]
  halo_len = min(lag, seq_len)

  if prev_x_acc is not None and halo_len > 0:
    halo_start = w1 - lag
    halo_slice = prev_x_acc[:, halo_start : halo_start + halo_len, :]
    halo_padded = lax.pad(
        halo_slice,
        zero,
        ((0, 0, 0), (0, seq_len - halo_len, 0), (0, 0, 0)),
    )
    shifted = jnp.where(in_body[None, :, None], x_body, halo_padded)
  else:
    shifted = x_body

  if seg is not None:
    zero_seg = jnp.asarray(0, dtype=seg.dtype)
    if body_len > 0:
      seg_body = lax.pad(
          seg[:, :body_len], zero_seg, ((0, 0, 0), (lag, 0, 0))
      )
    else:
      seg_body = jnp.zeros_like(seg)

    if prev_seg is not None and halo_len > 0:
      halo_start = w1 - lag
      pseg_slice = prev_seg[:, halo_start : halo_start + halo_len]
      pseg_padded = lax.pad(
          pseg_slice, zero_seg, ((0, 0, 0), (0, seq_len - halo_len, 0))
      )
      seg_shifted = jnp.where(in_body[None, :], seg_body, pseg_padded)
      valid = seg_shifted == seg
    else:
      valid = in_body[None, :] & (seg_body == seg)
    shifted = jnp.where(valid[:, :, None], shifted, zero)

  return shifted


def _causal_depthwise_conv1d_impl(
    *operands,
    has_prev_x: bool,
    has_seg: bool,
    has_prev_seg: bool,
    per_batch_weight: bool,
    acc_dtype: np.dtype,
) -> Array:
  x, weight, prev_x, seg, prev_seg = _unpack_operands(
      operands,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )
  seq_len = x.shape[1]
  width = weight.shape[1] if per_batch_weight else weight.shape[0]
  w1 = width - 1

  x_acc = x.astype(acc_dtype)
  w_acc = weight.astype(acc_dtype)
  prev_x_acc = prev_x.astype(acc_dtype) if prev_x is not None else None

  out = x_acc * _weight_for_lag(w_acc, 0, per_batch_weight)
  for lag in range(1, width):
    shifted = _shifted_x_for_lag(
        x_acc, prev_x_acc, seg, prev_seg, lag, seq_len, w1
    )
    out = out + shifted * _weight_for_lag(w_acc, lag, per_batch_weight)
  return out.astype(x.dtype)


def _causal_depthwise_conv1d_abstract_eval(
    *avals,
    has_prev_x: bool,
    has_seg: bool,
    has_prev_seg: bool,
    per_batch_weight: bool,
    acc_dtype: np.dtype,
) -> core.ShapedArray:
  del has_prev_x, has_seg, has_prev_seg, per_batch_weight, acc_dtype
  x_aval = avals[0]
  return core.ShapedArray(x_aval.shape, x_aval.dtype)


def _causal_depthwise_conv1d_jvp(primals, tangents, **params):
  has_prev_x = params["has_prev_x"]
  has_seg = params["has_seg"]
  has_prev_seg = params["has_prev_seg"]
  x, weight, prev_x, seg, prev_seg = _unpack_operands(
      primals,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )
  dx, dw, dprev_x, _, _ = _unpack_operands(
      tangents,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )

  primal_out = causal_depthwise_conv1d_p.bind(*primals, **params)

  dx_is_zero = type(dx) is ad.Zero
  dprev_is_zero = (not has_prev_x) or (type(dprev_x) is ad.Zero)
  dw_is_zero = type(dw) is ad.Zero

  tangent_out = None
  if not (dx_is_zero and dprev_is_zero):
    dx_mat = jnp.zeros_like(x) if dx_is_zero else dx
    dprev_mat = None
    if has_prev_x:
      dprev_mat = jnp.zeros_like(prev_x) if type(dprev_x) is ad.Zero else dprev_x
    ops_x = _pack_operands(dx_mat, weight, dprev_mat, seg, prev_seg)
    tangent_out = causal_depthwise_conv1d_p.bind(*ops_x, **params)

  if not dw_is_zero:
    ops_w = _pack_operands(x, dw, prev_x, seg, prev_seg)
    term_w = causal_depthwise_conv1d_p.bind(*ops_w, **params)
    tangent_out = term_w if tangent_out is None else (tangent_out + term_w)

  if tangent_out is None:
    tangent_out = ad.Zero.from_primal_value(primal_out)

  return primal_out, tangent_out


def _causal_depthwise_conv1d_transpose(ct, *operands, **params):
  has_prev_x = params["has_prev_x"]
  has_seg = params["has_seg"]
  has_prev_seg = params["has_prev_seg"]
  per_batch_weight = params["per_batch_weight"]
  acc_dtype = params["acc_dtype"]

  x, weight, prev_x, seg, prev_seg = _unpack_operands(
      operands,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )

  if type(ct) is ad.Zero:
    return tuple(
        ad.Zero(op.aval) if ad.is_undefined_primal(op) else None
        for op in operands
    )

  x_undef = ad.is_undefined_primal(x)
  w_undef = ad.is_undefined_primal(weight)
  prev_x_undef = has_prev_x and ad.is_undefined_primal(prev_x)

  ct_acc = ct.astype(acc_dtype)
  zero = jnp.asarray(0, dtype=acc_dtype)
  batch_size, seq_len, channels = ct.shape
  width = weight.aval.shape[1] if (w_undef and per_batch_weight) else (
      weight.aval.shape[0] if w_undef else (
          weight.shape[1] if per_batch_weight else weight.shape[0]
      )
  )
  w1 = width - 1

  # Case 1: linear in weight (x and prev_x are primals).
  if w_undef:
    x_acc = x.astype(acc_dtype)
    prev_x_acc = prev_x.astype(acc_dtype) if prev_x is not None else None
    dw_terms = []
    reduce_axes = (1,) if per_batch_weight else (0, 1)
    for lag in range(width):
      shifted = _shifted_x_for_lag(
          x_acc, prev_x_acc, seg, prev_seg, lag, seq_len, w1
      )
      dw_terms.append(jnp.sum(shifted * ct_acc, axis=reduce_axes))
    stack_axis = 1 if per_batch_weight else 0
    dw = jnp.stack(dw_terms, axis=stack_axis).astype(weight.aval.dtype)
    res = [None, dw]
    if has_prev_x:
      res.append(None)
    if has_seg:
      res.append(None)
    if has_prev_seg:
      res.append(None)
    return tuple(res)

  # Case 2: linear in x and/or prev_x (weight is primal).
  w_acc = weight.astype(acc_dtype)
  dx = None
  dprev_x = None

  if x_undef:
    dx_acc = ct_acc * _weight_for_lag(w_acc, 0, per_batch_weight)
    t_idx = lax.iota(np.int32, seq_len)
    for lag in range(1, width):
      body_len = max(seq_len - lag, 0)
      if body_len == 0:
        break
      ct_shift = lax.pad(
          ct_acc[:, lag:, :], zero, ((0, 0, 0), (0, lag, 0), (0, 0, 0))
      )
      if seg is not None:
        zero_seg = jnp.asarray(0, dtype=seg.dtype)
        seg_fwd = lax.pad(seg[:, lag:], zero_seg, ((0, 0, 0), (0, lag, 0)))
        valid = (t_idx < body_len)[None, :] & (seg_fwd == seg)
        ct_shift = jnp.where(valid[:, :, None], ct_shift, zero)
      dx_acc = dx_acc + ct_shift * _weight_for_lag(w_acc, lag, per_batch_weight)
    dx = dx_acc.astype(x.aval.dtype)

  if prev_x_undef:
    dprev_acc = jnp.zeros((batch_size, w1, channels), dtype=acc_dtype)
    for lag in range(1, width):
      halo_len = min(lag, seq_len)
      if halo_len == 0:
        continue
      halo_start = w1 - lag
      ct_head = ct_acc[:, :halo_len, :]
      if seg is not None:
        if prev_seg is not None:
          pseg_slice = prev_seg[:, halo_start : halo_start + halo_len]
          valid = pseg_slice == seg[:, :halo_len]
          ct_head = jnp.where(valid[:, :, None], ct_head, zero)
        else:
          continue
      contrib = ct_head * _weight_for_lag(w_acc, lag, per_batch_weight)
      pad_right = w1 - halo_start - halo_len
      dprev_acc = dprev_acc + lax.pad(
          contrib, zero, ((0, 0, 0), (halo_start, pad_right, 0), (0, 0, 0))
      )
    dprev_x = dprev_acc.astype(prev_x.aval.dtype)

  res = [dx, None]
  if has_prev_x:
    res.append(dprev_x)
  if has_seg:
    res.append(None)
  if has_prev_seg:
    res.append(None)
  return tuple(res)


def _causal_depthwise_conv1d_batching(batched_args, batch_dims, **params):
  has_prev_x = params["has_prev_x"]
  has_seg = params["has_seg"]
  has_prev_seg = params["has_prev_seg"]
  per_batch_weight = params["per_batch_weight"]

  x, weight, prev_x, seg, prev_seg = _unpack_operands(
      batched_args,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )
  bx, bw, bprev_x, bseg, bprev_seg = _unpack_operands(
      batch_dims,
      has_prev_x=has_prev_x,
      has_seg=has_seg,
      has_prev_seg=has_prev_seg,
  )

  # Determine vmap batch size V from the first batched operand.
  vmap_size = None
  for arg, bdim in zip(batched_args, batch_dims):
    if bdim is not None:
      vmap_size = arg.shape[bdim]
      break
  assert vmap_size is not None

  def _align_batch_leading(arr, bdim):
    if arr is None:
      return None
    if bdim is None:
      arr_exp = jnp.broadcast_to(arr[None, ...], (vmap_size,) + arr.shape)
    else:
      arr_exp = batching.moveaxis(arr, bdim, 0)
    return arr_exp.reshape((vmap_size * arr_exp.shape[1],) + arr_exp.shape[2:])

  x_flat = _align_batch_leading(x, bx)
  orig_b = x.shape[1 if bx == 0 else 0] if bx is not None else x.shape[0]
  prev_x_flat = _align_batch_leading(prev_x, bprev_x)
  seg_flat = _align_batch_leading(seg, bseg)
  prev_seg_flat = _align_batch_leading(prev_seg, bprev_seg)

  if bw is None and not per_batch_weight:
    w_flat = weight
    new_per_batch_weight = False
  elif bw is None and per_batch_weight:
    w_flat = _align_batch_leading(weight, bw)
    new_per_batch_weight = True
  elif bw is not None and not per_batch_weight:
    # weight: [V, W, C] -> [V, B, W, C] -> [V * B, W, C]
    w_moved = batching.moveaxis(weight, bw, 0)
    w_bcast = jnp.broadcast_to(
        w_moved[:, None, :, :],
        (vmap_size, orig_b, w_moved.shape[1], w_moved.shape[2]),
    )
    w_flat = w_bcast.reshape((vmap_size * orig_b, w_moved.shape[1], w_moved.shape[2]))
    new_per_batch_weight = True
  else:
    w_flat = _align_batch_leading(weight, bw)
    new_per_batch_weight = True

  new_params = dict(params, per_batch_weight=new_per_batch_weight)
  new_ops = _pack_operands(x_flat, w_flat, prev_x_flat, seg_flat, prev_seg_flat)
  out_flat = causal_depthwise_conv1d_p.bind(*new_ops, **new_params)
  out = out_flat.reshape((vmap_size, orig_b, out_flat.shape[1], out_flat.shape[2]))
  return out, 0


causal_depthwise_conv1d_p.def_impl(_causal_depthwise_conv1d_impl)
causal_depthwise_conv1d_p.def_abstract_eval(
    _causal_depthwise_conv1d_abstract_eval
)
mlir.register_lowering(
    causal_depthwise_conv1d_p,
    mlir.lower_fun(_causal_depthwise_conv1d_impl, multiple_results=False),
)
ad.primitive_jvps[causal_depthwise_conv1d_p] = _causal_depthwise_conv1d_jvp
ad.primitive_transposes[causal_depthwise_conv1d_p] = (
    _causal_depthwise_conv1d_transpose
)
batching.primitive_batchers[causal_depthwise_conv1d_p] = (
    _causal_depthwise_conv1d_batching
)


def causal_depthwise_conv1d(
    x: ArrayLike,
    weight: ArrayLike,
    *,
    prev_x: ArrayLike | None = None,
    segment_ids: ArrayLike | None = None,
    prev_seg: ArrayLike | None = None,
    accumulate_dtype: DTypeLike | None = None,
) -> Array:
  """Causal 1D depthwise convolution with zero-concat halo and segment masking.

  Computes::

      out[..., t, c] = sum_{lag=0}^{W-1} weight[lag, c] * x_ext[..., t - lag, c]

  where tokens with ``t - lag < 0`` read from ``prev_x`` (when provided) or zero,
  and contributions from tokens with a different segment ID are zeroed out.

  Args:
    x: Input tensor of shape ``(..., S, C)`` with floating-point dtype.
    weight: Depthwise filter weights of shape ``(W, C)`` with ``W >= 1``, where
      ``weight[0]`` multiplies the current token and ``weight[lag]`` multiplies
      token ``t - lag``.
    prev_x: Optional causal history halo of shape ``(..., W - 1, C)`` ordered
      oldest-to-newest (``prev_x[..., -1, :]`` is token ``t = -1``).
    segment_ids: Optional integer segment IDs of shape ``(..., S)``.
    prev_seg: Optional integer segment IDs for ``prev_x`` of shape
      ``(..., W - 1)``. Required when both ``prev_x`` and ``segment_ids`` are
      provided.
    accumulate_dtype: Accumulation dtype (defaults to promoting ``x.dtype``
      with ``float32``).

  Returns:
    Output array of the same shape and dtype as ``x``.
  """
  x_arr = jnp.asarray(x)
  w_arr = jnp.asarray(weight)
  if x_arr.ndim < 2:
    raise ValueError(
        f"causal_depthwise_conv1d requires x.ndim >= 2 (..., S, C); got {x_arr.shape}"
    )
  if w_arr.ndim != 2:
    raise ValueError(
        f"causal_depthwise_conv1d requires weight.ndim == 2 (W, C); got {w_arr.shape}"
    )
  width, channels = w_arr.shape
  if width < 1:
    raise ValueError(f"causal_depthwise_conv1d requires W >= 1; got {width}")
  if x_arr.shape[-1] != channels:
    raise ValueError(
        f"Channel mismatch: x.shape={x_arr.shape}, weight.shape={w_arr.shape}"
    )

  batch_dims = x_arr.shape[:-2]
  seq_len = x_arr.shape[-2]
  flat_b = math.prod(batch_dims) if batch_dims else 1
  w1 = width - 1

  prev_x_arr = None
  if prev_x is not None:
    prev_x_arr = jnp.asarray(prev_x)
    expected_prev_shape = (*batch_dims, w1, channels)
    if prev_x_arr.shape != expected_prev_shape:
      raise ValueError(
          f"prev_x shape mismatch: expected {expected_prev_shape}, got {prev_x_arr.shape}"
      )
    if w1 == 0:
      prev_x_arr = None

  seg_arr = None
  if segment_ids is not None:
    seg_arr = jnp.asarray(segment_ids)
    expected_seg_shape = (*batch_dims, seq_len)
    if seg_arr.shape != expected_seg_shape:
      raise ValueError(
          f"segment_ids shape mismatch: expected {expected_seg_shape}, got {seg_arr.shape}"
      )

  prev_seg_arr = None
  if prev_seg is not None:
    if prev_x is None:
      raise ValueError("prev_seg requires prev_x to be provided")
    prev_seg_arr = jnp.asarray(prev_seg)
    expected_pseg_shape = (*batch_dims, w1)
    if prev_seg_arr.shape != expected_pseg_shape:
      raise ValueError(
          f"prev_seg shape mismatch: expected {expected_pseg_shape}, got {prev_seg_arr.shape}"
      )
    if w1 == 0 or seg_arr is None:
      prev_seg_arr = None
  elif seg_arr is not None and prev_x_arr is not None:
    raise ValueError(
        "prev_seg must be provided when both segment_ids and prev_x are given"
    )

  if accumulate_dtype is None:
    acc_np_dtype = np.dtype(dtypes.promote_types(x_arr.dtype, np.float32))
  else:
    acc_np_dtype = np.dtype(dtypes.canonicalize_dtype(accumulate_dtype))

  x_3d = x_arr.reshape((flat_b, seq_len, channels))
  prev_x_3d = (
      prev_x_arr.reshape((flat_b, w1, channels))
      if prev_x_arr is not None
      else None
  )
  seg_2d = seg_arr.reshape((flat_b, seq_len)) if seg_arr is not None else None
  prev_seg_2d = (
      prev_seg_arr.reshape((flat_b, w1)) if prev_seg_arr is not None else None
  )

  ops = _pack_operands(x_3d, w_arr, prev_x_3d, seg_2d, prev_seg_2d)
  out_3d = causal_depthwise_conv1d_p.bind(
      *ops,
      has_prev_x=prev_x_3d is not None,
      has_seg=seg_2d is not None,
      has_prev_seg=prev_seg_2d is not None,
      per_batch_weight=False,
      acc_dtype=acc_np_dtype,
  )
  return out_3d.reshape((*batch_dims, seq_len, channels))

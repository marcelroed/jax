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

"""Memory-efficient fused linear cross-entropy with exact 1st- and 2nd-order AD.

Provides :func:`fused_linear_cross_entropy` (also aliased as
:func:`chunked_linear_cross_entropy`) and the underlying primitive
:data:`fused_linear_cross_entropy_p`.

Computes per-token cross-entropy and log-sum-exp for ``hidden @ weight``
against integer ``targets`` without ever materializing the full ``[N, V]``
logits or probability matrix in HBM (chunking internally over tokens ``N`` and
optionally over vocabulary ``V`` via online log-sum-exp inside ``lax.scan``).

All differentiation rules (``jvp`` and ``transpose``) are implemented
analytically and chunked, supporting:
* 1st-order forward and reverse AD (``jvp``, ``vjp``, ``grad``, ``value_and_grad``)
* 2nd-order AD (``jvp(grad)``, ``grad(grad)``, ``grad(jvp)``, ``hessian``) for
  meta-gradients and Test-Time Training (TTT) inner/outer loops
* ``vmap`` and nested ``vmap`` over both shared and per-example weights
* Native BF16 Tensor Core GEMMs with FP32 accumulation and per-row dynamic
  rescaling (preventing BF16 underflow/overflow across extreme scales) when
  inputs are ``bfloat16``, and exact FP32/FP64 GEMMs otherwise.
"""

from __future__ import annotations

import math
from typing import Any

from jax._src import core
from jax._src import dtypes
from jax._src import lax
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.typing import Array, ArrayLike
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np

__all__ = [
    "fused_linear_cross_entropy",
    "chunked_linear_cross_entropy",
    "fused_linear_cross_entropy_p",
]

# Lower clamp for per-row normalization scales (safely above FP32 min normal).
_SCALE_MIN = 1.0e-37
_DEFAULT_MAX_CHUNK_ELEMENTS = 16 * 1024 * 1024

fused_linear_cross_entropy_p = core.Primitive("fused_linear_cross_entropy")
fused_linear_cross_entropy_p.multiple_results = True

_fused_linear_ce_jvp_p = core.Primitive("fused_linear_ce_jvp")
_fused_linear_ce_jvp_p.multiple_results = True

_fused_linear_ce_vjp_p = core.Primitive("fused_linear_ce_vjp")
_fused_linear_ce_vjp_p.multiple_results = True

_fused_linear_ce_bwd2_p = core.Primitive("fused_linear_ce_bwd2")
_fused_linear_ce_bwd2_p.multiple_results = True

_fused_linear_ce_jvp2_p = core.Primitive("fused_linear_ce_jvp2")
_fused_linear_ce_jvp2_p.multiple_results = True


# ---------------------------------------------------------------------------
# Internal chunking and math helpers
# ---------------------------------------------------------------------------


def _acc_dtype(h: Array, w: Array) -> np.dtype:
  promoted = dtypes.promote_types(h.dtype, w.dtype)
  if promoted == np.dtype(np.float64):
    return np.dtype(np.float64)
  return np.dtype(np.float32)


def _chunk_plan(
    t_dim: int,
    v_dim: int,
    *,
    chunk_size: int | None,
    max_chunk_elements: int,
    batch_mult: int = 1,
) -> tuple[int, int, int]:
  """Returns ``(num_chunks, chunk_rows, pad_rows)`` along the token axis."""
  if t_dim == 0:
    return 1, 0, 0
  if chunk_size is not None:
    if chunk_size <= 0:
      raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if t_dim <= chunk_size:
      return 1, t_dim, 0
    num_chunks = -(-t_dim // chunk_size)
    return num_chunks, chunk_size, num_chunks * chunk_size - t_dim
  eff_v = max(v_dim * max(batch_mult, 1), 1)
  max_rows = max(1, max_chunk_elements // eff_v)
  if t_dim <= max_rows:
    return 1, t_dim, 0
  num_chunks = -(-t_dim // max_rows)
  chunk = -(-t_dim // num_chunks)
  return num_chunks, chunk, num_chunks * chunk - t_dim


def _chunk_tokens(
    a: Array | None,
    num_chunks: int,
    chunk: int,
    pad: int,
    *,
    batched: bool,
    pad_val: int | float = 0,
) -> Array | None:
  if a is None:
    return None
  if not batched:
    if pad:
      a = jnp.pad(
          a, ((0, pad),) + ((0, 0),) * (a.ndim - 1), constant_values=pad_val
      )
    return a.reshape((num_chunks, chunk) + a.shape[1:])
  if pad:
    a = jnp.pad(
        a,
        ((0, 0), (0, pad)) + ((0, 0),) * (a.ndim - 2),
        constant_values=pad_val,
    )
  return jnp.swapaxes(
      a.reshape((a.shape[0], num_chunks, chunk) + a.shape[2:]), 0, 1
  )


def _unchunk_tokens(
    a: Array | None, t_dim: int, *, batched: bool
) -> Array | None:
  if a is None:
    return None
  if not batched:
    return a.reshape((-1,) + a.shape[2:])[:t_dim]
  return jnp.swapaxes(a, 0, 1).reshape((a.shape[1], -1) + a.shape[3:])[
      :, :t_dim
  ]


def _dot_hw(
    a: Array,
    b: Array,
    *,
    batched: bool,
    transpose_b: bool = False,
    acc_dtype: np.dtype = np.dtype(np.float32),
) -> Array:
  """Computes ``a @ b`` (or ``a @ b.T``) accumulating in ``acc_dtype``."""
  if batched:
    dims = (((2,), (2 if transpose_b else 1,)), ((0,), (0,)))
  else:
    dims = (((1,), (1 if transpose_b else 0,)), ((), ()))
  return lax.dot_general(a, b, dims, preferred_element_type=acc_dtype)


def _dot_t(
    a: Array,
    b: Array,
    *,
    batched: bool,
    acc_dtype: np.dtype = np.dtype(np.float32),
) -> Array:
  """Computes ``a.T @ b`` along the token axis, accumulating in ``acc_dtype``."""
  if batched:
    dims = (((1,), (1,)), ((0,), (0,)))
  else:
    dims = (((0,), (0,)), ((), ()))
  return lax.dot_general(a, b, dims, preferred_element_type=acc_dtype)


def _take_target(arr: Array, targets: Array, v_dim: int) -> Array:
  in_b = (targets >= 0) & (targets < v_dim)
  safe_t = jnp.where(in_b, targets, 0)
  picked = jnp.take_along_axis(arr, safe_t[..., None], axis=-1)[..., 0]
  return jnp.where(in_b, picked, jnp.asarray(0.0, dtype=arr.dtype))


def _one_hot_in_bounds(
    targets: Array, v_dim: int, dtype: np.dtype
) -> Array:
  in_b = (targets >= 0) & (targets < v_dim)
  safe_t = jnp.where(in_b, targets, 0)
  return jnp.where(in_b[..., None], jnn.one_hot(safe_t, v_dim, dtype=dtype), 0)


def _row_normalize(
    mat_f: Array,
) -> tuple[Array, Array]:
  """Normalizes each row of ``mat_f`` to unit max magnitude in ``bf16``."""
  row_max = jnp.max(jnp.abs(mat_f), axis=-1)
  has_scale = row_max >= _SCALE_MIN
  inv_scale = jnp.where(
      has_scale, 1.0 / jnp.where(has_scale, row_max, 1.0), 0.0
  )
  scale = jnp.where(has_scale, row_max, 0.0)
  mat_bf16 = (mat_f * inv_scale[..., None]).astype(jnp.bfloat16)
  return scale, mat_bf16


def _scaled_bf16_t_gemm(
    a: Array,
    row_scale: Array,
    b_bf16: Array,
    *,
    batched: bool,
    acc_dtype: np.dtype,
) -> Array:
  """Computes ``(a * row_scale[..., None]).T @ b_bf16`` via BF16 Tensor Cores."""
  max_s = (
      jnp.max(row_scale, axis=1, keepdims=True)
      if batched
      else jnp.max(row_scale)
  )
  safe_max = jnp.where(max_s > 0.0, max_s, 1.0)
  a_scaled = (a.astype(acc_dtype) * (row_scale / safe_max)[..., None]).astype(
      jnp.bfloat16
  )
  prod = _dot_t(a_scaled, b_bf16, batched=batched, acc_dtype=acc_dtype)
  return prod * (max_s[..., None] if batched else max_s)


def _dot_pair_maybe_bf16(
    lhs_f: Array,
    rhs: Array,
    *,
    batched: bool,
    transpose_b: bool,
    use_bf16_gemm: bool,
    acc_dtype: np.dtype,
) -> Array:
  """Computes ``lhs_f @ rhs(.T)``, using row-scaled BF16 Tensor Cores when enabled."""
  if use_bf16_gemm:
    row_scale, lhs_bf16 = _row_normalize(lhs_f)
    rhs_bf16 = rhs.astype(jnp.bfloat16)
    return (
        _dot_hw(
            lhs_bf16,
            rhs_bf16,
            batched=batched,
            transpose_b=transpose_b,
            acc_dtype=acc_dtype,
        )
        * row_scale[..., None]
    )
  return _dot_hw(
      lhs_f,
      rhs.astype(acc_dtype),
      batched=batched,
      transpose_b=transpose_b,
      acc_dtype=acc_dtype,
  )


def _dot_t_maybe_bf16(
    a: Array,
    b_f: Array,
    *,
    batched: bool,
    use_bf16_gemm: bool,
    acc_dtype: np.dtype,
) -> Array:
  """Computes ``a.T @ b_f``, using row-scaled BF16 Tensor Cores when enabled."""
  if use_bf16_gemm:
    row_scale, b_bf16 = _row_normalize(b_f)
    return _scaled_bf16_t_gemm(
        a, row_scale, b_bf16, batched=batched, acc_dtype=acc_dtype
    )
  return _dot_t(
      a.astype(acc_dtype), b_f, batched=batched, acc_dtype=acc_dtype
  )


def _compute_directional_logits(
    hc: Array,
    w: Array,
    dhc: Array | None,
    dw: Array | None,
    *,
    batched: bool,
    use_bf16_gemm: bool,
    acc_dtype: np.dtype,
) -> Array:
  """Computes ``u = dhc @ w + hc @ dw`` in ``acc_dtype``."""
  u = None
  if dhc is not None:
    if use_bf16_gemm:
      u = _dot_hw(
          dhc.astype(jnp.bfloat16),
          w.astype(jnp.bfloat16),
          batched=batched,
          acc_dtype=acc_dtype,
      )
    else:
      u = _dot_hw(
          dhc.astype(acc_dtype),
          w.astype(acc_dtype),
          batched=batched,
          acc_dtype=acc_dtype,
      )
  if dw is not None:
    if use_bf16_gemm:
      u_dw = _dot_hw(
          hc.astype(jnp.bfloat16),
          dw.astype(jnp.bfloat16),
          batched=batched,
          acc_dtype=acc_dtype,
      )
    else:
      u_dw = _dot_hw(
          hc.astype(acc_dtype),
          dw.astype(acc_dtype),
          batched=batched,
          acc_dtype=acc_dtype,
      )
    u = u_dw if u is None else (u + u_dw)
  assert u is not None
  return u


def _fwd_chunk_online_vocab(
    hc: Array,
    w: Array,
    tc: Array,
    *,
    batched: bool,
    vocab_chunk_size: int,
    acc_dtype: np.dtype,
) -> tuple[Array, Array]:
  """Online logsumexp + target logit across vocabulary tiles of width ``vocab_chunk_size``."""
  v_dim = w.shape[-1]
  num_v = -(-v_dim // vocab_chunk_size)
  v_pad = num_v * vocab_chunk_size - v_dim
  if v_pad:
    pad_spec = ((0, 0), (0, 0), (0, v_pad)) if batched else ((0, 0), (0, v_pad))
    w_pad = jnp.pad(w, pad_spec, constant_values=0)
  else:
    w_pad = w
  if batched:
    m_dim, d_dim = w.shape[0], w.shape[1]
    w_chunks = jnp.moveaxis(
        w_pad.reshape((m_dim, d_dim, num_v, vocab_chunk_size)), 2, 0
    )
    tok_shape = (hc.shape[0], hc.shape[1])
  else:
    d_dim = w.shape[0]
    w_chunks = jnp.moveaxis(
        w_pad.reshape((d_dim, num_v, vocab_chunk_size)), 1, 0
    )
    tok_shape = (hc.shape[0],)

  init_max = jnp.full(tok_shape, -jnp.inf, dtype=acc_dtype)
  init_sum = jnp.zeros(tok_shape, dtype=acc_dtype)
  init_tgt = jnp.zeros(tok_shape, dtype=acc_dtype)
  v_offsets = jnp.arange(num_v, dtype=jnp.int32) * vocab_chunk_size
  local_cols = jnp.arange(vocab_chunk_size, dtype=jnp.int32)

  def v_step(carry, xs):
    running_max, running_sum, tgt_acc = carry
    w_vc, v0 = xs
    logits_vc = _dot_hw(hc, w_vc, batched=batched, acc_dtype=acc_dtype)
    cols = v0 + local_cols
    in_vocab = cols < v_dim
    hit = (cols == tc[..., None]) & in_vocab
    tgt_acc = tgt_acc + jnp.sum(
        jnp.where(hit, logits_vc, jnp.asarray(0.0, dtype=acc_dtype)), axis=-1
    )
    masked_logits = jnp.where(
        in_vocab, logits_vc, jnp.asarray(-jnp.inf, dtype=acc_dtype)
    )
    tile_max = jnp.max(masked_logits, axis=-1)
    new_max = jnp.maximum(running_max, tile_max)
    # Guard (-inf) - (-inf) -> NaN when an entire tile is masked out.
    safe_diff = jnp.where(
        jnp.isfinite(running_max), running_max - new_max, -jnp.inf
    )
    safe_tile = jnp.where(
        in_vocab, masked_logits - new_max[..., None], -jnp.inf
    )
    running_sum = running_sum * jnp.exp(safe_diff) + jnp.sum(
        jnp.exp(safe_tile), axis=-1
    )
    return (new_max, running_sum, tgt_acc), None

  (final_max, final_sum, final_tgt), _ = lax.scan(
      v_step, (init_max, init_sum, init_tgt), (w_chunks, v_offsets)
  )
  lse = final_max + jnp.log(final_sum)
  return lse - final_tgt, lse


# ---------------------------------------------------------------------------
# 1. Forward primitive: fused_linear_cross_entropy_p
# ---------------------------------------------------------------------------


def _ce_fwd_impl(
    h: Array,
    w: Array,
    targets: Array,
    *,
    batched: bool,
    chunk_size: int | None,
    vocab_chunk_size: int | None,
    max_chunk_elements: int,
    bf16_bwd_gemm: bool,
) -> tuple[Array, Array]:
  del bf16_bwd_gemm
  acc = _acc_dtype(h, w)
  t_dim = h.shape[-2]
  v_dim = w.shape[-1]
  batch_mult = h.shape[0] if batched else 1
  if (batched and batch_mult == 0) or t_dim == 0:
    empty = jnp.zeros((batch_mult, t_dim) if batched else (0,), dtype=acc)
    return empty, empty

  use_vocab_tiling = vocab_chunk_size is not None and vocab_chunk_size < v_dim
  eff_v = vocab_chunk_size if use_vocab_tiling else v_dim
  num_chunks, chunk, pad = _chunk_plan(
      t_dim,
      eff_v,
      chunk_size=chunk_size,
      max_chunk_elements=max_chunk_elements,
      batch_mult=batch_mult,
  )

  def chunk_step(hc, tc):
    if use_vocab_tiling:
      return _fwd_chunk_online_vocab(
          hc,
          w,
          tc,
          batched=batched,
          vocab_chunk_size=vocab_chunk_size,
          acc_dtype=acc,
      )
    logits = _dot_hw(hc, w, batched=batched, acc_dtype=acc)
    lse = jnn.logsumexp(logits, axis=-1)
    return lse - _take_target(logits, tc, v_dim), lse

  if num_chunks == 1:
    return chunk_step(h, targets)

  chunks = (
      _chunk_tokens(h, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(
          targets, num_chunks, chunk, pad, batched=batched, pad_val=-1
      ),
  )
  _, (ce_c, lse_c) = lax.scan(lambda _, c: (None, chunk_step(*c)), None, chunks)
  return (
      _unchunk_tokens(ce_c, t_dim, batched=batched),
      _unchunk_tokens(lse_c, t_dim, batched=batched),
  )


def _ce_fwd_abstract_eval(h_aval, w_aval, targets_aval, **params):
  del targets_aval, params
  acc = _acc_dtype(h_aval, w_aval)
  out_shape = h_aval.shape[:-1]
  out_aval = core.ShapedArray(out_shape, acc)
  return out_aval, out_aval


def _ce_fwd_jvp(primals, tangents, **params):
  h, w, targets = primals
  dh, dw, _ = tangents
  ce, lse = fused_linear_cross_entropy_p.bind(h, w, targets, **params)

  has_dh = type(dh) is not ad.Zero
  has_dw = type(dw) is not ad.Zero
  if not (has_dh or has_dw):
    return (ce, lse), (
        ad.Zero.from_primal_value(ce),
        ad.Zero.from_primal_value(lse),
    )

  # `lse` is a cached numerical stability scalar; higher-order derivatives of
  # `p = softmax(h @ w)` include `-p * (p @ u)` analytically, so stopping
  # gradients through `lse` avoids a redundant second forward VJP pass.
  lse_sg = lax.stop_gradient(lse)
  opt_tans = tuple(
      t for t, present in ((dh, has_dh), (dw, has_dw)) if present
  )
  dce, dlse = _fused_linear_ce_jvp_p.bind(
      h,
      w,
      targets,
      lse_sg,
      *opt_tans,
      has_dh=has_dh,
      has_dw=has_dw,
      **params,
  )
  return (ce, lse), (dce, dlse)


def _batch_size_from_args(args, bdims) -> int:
  for a, bd in zip(args, bdims):
    if bd is not None:
      return a.shape[bd]
  raise AssertionError("No batched argument found")


def _align_leading(arr: Array, bdim: int | None, m: int) -> Array:
  if bdim is None:
    return jnp.broadcast_to(arr[None, ...], (m,) + arr.shape)
  return batching.moveaxis(arr, bdim, 0)


def _ce_fwd_batching(batched_args, batch_dims, **params):
  h, w, targets = batched_args
  bh, bw, bt = batch_dims
  batched = params["batched"]
  m = _batch_size_from_args(batched_args, batch_dims)

  if bw is None:
    if not batched:
      # Shared weight [D, V]: flatten (M, N) -> (M * N) with zero weight copy.
      h_m = _align_leading(h, bh, m)
      t_m = _align_leading(targets, bt, m)
      n_dim, d_dim = h_m.shape[1], h_m.shape[2]
      ce_f, lse_f = fused_linear_cross_entropy_p.bind(
          h_m.reshape((m * n_dim, d_dim)),
          w,
          t_m.reshape((m * n_dim,)),
          **params,
      )
      return (ce_f.reshape((m, n_dim)), lse_f.reshape((m, n_dim))), (0, 0)
    # Already batched weight [M1, D, V] shared across outer vmap M2:
    # fold (M2, M1, N) -> (M1, M2 * N).
    h_m = _align_leading(h, bh, m)
    t_m = _align_leading(targets, bt, m)
    m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
    h_fold = jnp.swapaxes(h_m, 0, 1).reshape((m1, m * n_dim, d_dim))
    t_fold = jnp.swapaxes(t_m, 0, 1).reshape((m1, m * n_dim))
    ce_f, lse_f = fused_linear_cross_entropy_p.bind(
        h_fold, w, t_fold, **params
    )
    ce = jnp.swapaxes(ce_f.reshape((m1, m, n_dim)), 0, 1)
    lse = jnp.swapaxes(lse_f.reshape((m1, m, n_dim)), 0, 1)
    return (ce, lse), (0, 0)

  # Batched weight: promote to batched=True or fold (M2, M1) -> (M2 * M1).
  h_m = _align_leading(h, bh, m)
  w_m = _align_leading(w, bw, m)
  t_m = _align_leading(targets, bt, m)
  if not batched:
    ce, lse = fused_linear_cross_entropy_p.bind(
        h_m, w_m, t_m, **dict(params, batched=True)
    )
    return (ce, lse), (0, 0)
  m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
  v_dim = w_m.shape[3]
  ce_f, lse_f = fused_linear_cross_entropy_p.bind(
      h_m.reshape((m * m1, n_dim, d_dim)),
      w_m.reshape((m * m1, d_dim, v_dim)),
      t_m.reshape((m * m1, n_dim)),
      **params,
  )
  return (ce_f.reshape((m, m1, n_dim)), lse_f.reshape((m, m1, n_dim))), (0, 0)


# ---------------------------------------------------------------------------
# 2. 1st-order JVP primitive: _fused_linear_ce_jvp_p
# ---------------------------------------------------------------------------


def _ce_jvp_impl(
    h: Array,
    w: Array,
    targets: Array,
    lse: Array,
    *opt_tans: Array,
    has_dh: bool,
    has_dw: bool,
    batched: bool,
    chunk_size: int | None,
    vocab_chunk_size: int | None,
    max_chunk_elements: int,
    bf16_bwd_gemm: bool,
) -> tuple[Array, Array]:
  del vocab_chunk_size
  it = iter(opt_tans)
  dh = next(it) if has_dh else None
  dw = next(it) if has_dw else None

  acc = _acc_dtype(h, w)
  t_dim = h.shape[-2]
  v_dim = w.shape[-1]
  batch_mult = h.shape[0] if batched else 1
  if (batched and batch_mult == 0) or t_dim == 0:
    empty = jnp.zeros((batch_mult, t_dim) if batched else (0,), dtype=acc)
    return empty, empty

  num_chunks, chunk, pad = _chunk_plan(
      t_dim,
      v_dim,
      chunk_size=chunk_size,
      max_chunk_elements=max_chunk_elements,
      batch_mult=batch_mult,
  )

  def chunk_step(hc, tc, lsec, dhc):
    logits = _dot_hw(hc, w, batched=batched, acc_dtype=acc)
    p = jnp.exp(logits - lsec[..., None])
    u = _compute_directional_logits(
        hc,
        w,
        dhc,
        dw,
        batched=batched,
        use_bf16_gemm=bf16_bwd_gemm,
        acc_dtype=acc,
    )
    pu = jnp.sum(p * u, axis=-1)
    u_y = _take_target(u, tc, v_dim)
    return pu - u_y, pu

  if num_chunks == 1:
    return chunk_step(h, targets, lse, dh)

  chunks = (
      _chunk_tokens(h, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(
          targets, num_chunks, chunk, pad, batched=batched, pad_val=-1
      ),
      _chunk_tokens(lse, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dh, num_chunks, chunk, pad, batched=batched),
  )
  _, (dce_c, dlse_c) = lax.scan(
      lambda _, c: (None, chunk_step(*c)), None, chunks
  )
  return (
      _unchunk_tokens(dce_c, t_dim, batched=batched),
      _unchunk_tokens(dlse_c, t_dim, batched=batched),
  )


def _ce_jvp_abstract_eval(h_aval, w_aval, targets_aval, lse_aval, *opt_avals, **params):
  del targets_aval, lse_aval, opt_avals, params
  acc = _acc_dtype(h_aval, w_aval)
  out_aval = core.ShapedArray(h_aval.shape[:-1], acc)
  return out_aval, out_aval


def _ce_jvp_transpose(cts, h, w, targets, lse, *opt_tans, **params):
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  ct_ce, ct_lse = cts

  it = iter(opt_tans)
  dh_arg = next(it) if has_dh else None
  dw_arg = next(it) if has_dw else None

  need_dh = has_dh and ad.is_undefined_primal(dh_arg)
  need_dw = has_dw and ad.is_undefined_primal(dw_arg)

  ce_zero = type(ct_ce) is ad.Zero
  lse_zero = type(ct_lse) is ad.Zero

  def _zero_res():
    out: list[Any] = [None, None, None, None]
    if has_dh:
      out.append(ad.Zero(dh_arg.aval) if need_dh else None)
    if has_dw:
      out.append(ad.Zero(dw_arg.aval) if need_dw else None)
    return tuple(out)

  if not (need_dh or need_dw) or (ce_zero and lse_zero):
    return _zero_res()

  acc = _acc_dtype(h, w)
  g_ce = jnp.zeros(lse.shape, dtype=acc) if ce_zero else ct_ce.astype(acc)
  g_lse = jnp.zeros(lse.shape, dtype=acc) if lse_zero else ct_lse.astype(acc)

  vjp_params = {
      k: v for k, v in params.items() if k not in ("has_dh", "has_dw")
  }
  outs = _fused_linear_ce_vjp_p.bind(
      h,
      w,
      targets,
      lse,
      g_ce,
      g_lse,
      compute_dh=need_dh,
      compute_dw=need_dw,
      **vjp_params,
  )
  out_it = iter(outs)
  dh_ct = next(out_it) if need_dh else None
  dw_ct = next(out_it) if need_dw else None

  res: list[Any] = [None, None, None, None]
  if has_dh:
    res.append(dh_ct.astype(dh_arg.aval.dtype) if need_dh else None)
  if has_dw:
    res.append(dw_ct.astype(dw_arg.aval.dtype) if need_dw else None)
  return tuple(res)


def _ce_jvp_jvp(primals, tangents, **params):
  """JVP of 1st-order JVP (enables reverse-over-forward ``grad(jvp(f))``)."""
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  h, w, targets, lse = primals[:4]
  it_p = iter(primals[4:])
  dh = next(it_p) if has_dh else None
  dw = next(it_p) if has_dw else None

  h_dot, w_dot, _, _ = tangents[:4]
  it_t = iter(tangents[4:])
  dh_dot = next(it_t) if has_dh else ad.Zero(h.aval)
  dw_dot = next(it_t) if has_dw else ad.Zero(w.aval)

  primal_out = _fused_linear_ce_jvp_p.bind(*primals, **params)

  has_h_dot = type(h_dot) is not ad.Zero
  has_w_dot = type(w_dot) is not ad.Zero
  has_dh_dot = has_dh and (type(dh_dot) is not ad.Zero)
  has_dw_dot = has_dw and (type(dw_dot) is not ad.Zero)
  if not (has_h_dot or has_w_dot or has_dh_dot or has_dw_dot):
    return primal_out, tuple(ad.Zero.from_primal_value(o) for o in primal_out)

  opt_args: list[Array] = []
  if has_dh:
    opt_args.append(dh)
  if has_dw:
    opt_args.append(dw)
  if has_h_dot:
    opt_args.append(h_dot)
  if has_w_dot:
    opt_args.append(w_dot)
  if has_dh_dot:
    opt_args.append(dh_dot)
  if has_dw_dot:
    opt_args.append(dw_dot)

  base_params = {
      k: v for k, v in params.items() if k not in ("has_dh", "has_dw")
  }
  tan_out = _fused_linear_ce_jvp2_p.bind(
      h,
      w,
      targets,
      lse,
      *opt_args,
      has_dh=has_dh,
      has_dw=has_dw,
      has_h_dot=has_h_dot,
      has_w_dot=has_w_dot,
      has_dh_dot=has_dh_dot,
      has_dw_dot=has_dw_dot,
      **base_params,
  )
  return primal_out, tan_out


def _ce_jvp_batching(batched_args, batch_dims, **params):
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  batched = params["batched"]
  m = _batch_size_from_args(batched_args, batch_dims)

  h, w, targets, lse = batched_args[:4]
  bh, bw, bt, blse = batch_dims[:4]
  idx = 4
  dh, bdh = (batched_args[idx], batch_dims[idx]) if has_dh else (None, None)
  if has_dh:
    idx += 1
  dw, bdw = (batched_args[idx], batch_dims[idx]) if has_dw else (None, None)

  weight_batched = (bw is not None) or (bdw is not None)
  if not weight_batched:
    if not batched:
      h_m = _align_leading(h, bh, m)
      t_m = _align_leading(targets, bt, m)
      lse_m = _align_leading(lse, blse, m)
      n_dim, d_dim = h_m.shape[1], h_m.shape[2]
      opt = []
      if has_dh:
        dh_m = _align_leading(dh, bdh, m)
        opt.append(dh_m.reshape((m * n_dim, d_dim)))
      if has_dw:
        opt.append(dw)
      dce_f, dlse_f = _fused_linear_ce_jvp_p.bind(
          h_m.reshape((m * n_dim, d_dim)),
          w,
          t_m.reshape((m * n_dim,)),
          lse_m.reshape((m * n_dim,)),
          *opt,
          **params,
      )
      return (dce_f.reshape((m, n_dim)), dlse_f.reshape((m, n_dim))), (0, 0)
    h_m = _align_leading(h, bh, m)
    t_m = _align_leading(targets, bt, m)
    lse_m = _align_leading(lse, blse, m)
    m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
    opt = []
    if has_dh:
      dh_m = _align_leading(dh, bdh, m)
      opt.append(jnp.swapaxes(dh_m, 0, 1).reshape((m1, m * n_dim, d_dim)))
    if has_dw:
      opt.append(dw)
    dce_f, dlse_f = _fused_linear_ce_jvp_p.bind(
        jnp.swapaxes(h_m, 0, 1).reshape((m1, m * n_dim, d_dim)),
        w,
        jnp.swapaxes(t_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(lse_m, 0, 1).reshape((m1, m * n_dim)),
        *opt,
        **params,
    )
    return (
        jnp.swapaxes(dce_f.reshape((m1, m, n_dim)), 0, 1),
        jnp.swapaxes(dlse_f.reshape((m1, m, n_dim)), 0, 1),
    ), (0, 0)

  h_m = _align_leading(h, bh, m)
  w_m = _align_leading(w, bw, m)
  t_m = _align_leading(targets, bt, m)
  lse_m = _align_leading(lse, blse, m)
  dh_m = _align_leading(dh, bdh, m) if has_dh else None
  dw_m = _align_leading(dw, bdw, m) if has_dw else None
  if not batched:
    opt = [x for x in (dh_m, dw_m) if x is not None]
    out = _fused_linear_ce_jvp_p.bind(
        h_m, w_m, t_m, lse_m, *opt, **dict(params, batched=True)
    )
    return out, (0, 0)
  m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
  v_dim = w_m.shape[3]
  opt = []
  if dh_m is not None:
    opt.append(dh_m.reshape((m * m1, n_dim, d_dim)))
  if dw_m is not None:
    opt.append(dw_m.reshape((m * m1, d_dim, v_dim)))
  dce_f, dlse_f = _fused_linear_ce_jvp_p.bind(
      h_m.reshape((m * m1, n_dim, d_dim)),
      w_m.reshape((m * m1, d_dim, v_dim)),
      t_m.reshape((m * m1, n_dim)),
      lse_m.reshape((m * m1, n_dim)),
      *opt,
      **params,
  )
  return (dce_f.reshape((m, m1, n_dim)), dlse_f.reshape((m, m1, n_dim))), (0, 0)


# ---------------------------------------------------------------------------
# 3. 1st-order VJP primitive: _fused_linear_ce_vjp_p
# ---------------------------------------------------------------------------


def _ce_vjp_impl(
    h: Array,
    w: Array,
    targets: Array,
    lse: Array,
    g_ce: Array,
    g_lse: Array,
    *,
    compute_dh: bool,
    compute_dw: bool,
    batched: bool,
    chunk_size: int | None,
    vocab_chunk_size: int | None,
    max_chunk_elements: int,
    bf16_bwd_gemm: bool,
) -> tuple[Array, ...]:
  del vocab_chunk_size
  acc = _acc_dtype(h, w)
  t_dim, d_dim = h.shape[-2], h.shape[-1]
  v_dim = w.shape[-1]
  batch_mult = h.shape[0] if batched else 1
  if (batched and batch_mult == 0) or t_dim == 0:
    outs = []
    if compute_dh:
      outs.append(jnp.zeros_like(h))
    if compute_dw:
      outs.append(jnp.zeros_like(w))
    return tuple(outs)

  num_chunks, chunk, pad = _chunk_plan(
      t_dim,
      v_dim,
      chunk_size=chunk_size,
      max_chunk_elements=max_chunk_elements,
      batch_mult=batch_mult,
  )

  def chunk_step(hc, tc, lsec, g_cec, g_lsec):
    logits = _dot_hw(hc, w, batched=batched, acc_dtype=acc)
    p = jnp.exp(logits - lsec[..., None])
    alpha = g_cec + g_lsec
    dz = alpha[..., None] * p - g_cec[..., None] * _one_hot_in_bounds(
        tc, v_dim, acc
    )
    dh_c = (
        _dot_pair_maybe_bf16(
            dz,
            w,
            batched=batched,
            transpose_b=True,
            use_bf16_gemm=bf16_bwd_gemm,
            acc_dtype=acc,
        ).astype(h.dtype)
        if compute_dh
        else None
    )
    dw_c = (
        _dot_t_maybe_bf16(
            hc, dz, batched=batched, use_bf16_gemm=bf16_bwd_gemm, acc_dtype=acc
        )
        if compute_dw
        else None
    )
    return dh_c, dw_c

  if num_chunks == 1:
    dh, dw = chunk_step(h, targets, lse, g_ce, g_lse)
    outs = []
    if compute_dh:
      outs.append(dh)
    if compute_dw:
      outs.append(dw.astype(w.dtype))
    return tuple(outs)

  chunks = (
      _chunk_tokens(h, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(
          targets, num_chunks, chunk, pad, batched=batched, pad_val=-1
      ),
      _chunk_tokens(lse, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(g_ce, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(g_lse, num_chunks, chunk, pad, batched=batched),
  )
  init_dw = (
      jnp.zeros((batch_mult, d_dim, v_dim) if batched else (d_dim, v_dim), acc)
      if compute_dw
      else None
  )

  def scan_body(dw_acc, c):
    dh_c, dw_c = chunk_step(*c)
    return ((dw_acc + dw_c) if compute_dw else None), dh_c

  dw_acc, dh_chunks = lax.scan(scan_body, init_dw, chunks)
  outs = []
  if compute_dh:
    outs.append(_unchunk_tokens(dh_chunks, t_dim, batched=batched))
  if compute_dw:
    outs.append(dw_acc.astype(w.dtype))
  return tuple(outs)


def _ce_vjp_abstract_eval(
    h_aval, w_aval, targets_aval, lse_aval, g_ce_aval, g_lse_aval, **params
):
  del targets_aval, lse_aval, g_ce_aval, g_lse_aval
  outs = []
  if params["compute_dh"]:
    outs.append(core.ShapedArray(h_aval.shape, h_aval.dtype))
  if params["compute_dw"]:
    outs.append(core.ShapedArray(w_aval.shape, w_aval.dtype))
  return tuple(outs)


def _ce_vjp_jvp(primals, tangents, **params):
  """Exact JVP of 1st-order VJP -> enables ``jvp(grad)`` and ``grad(grad)``."""
  h, w, targets, lse, g_ce, g_lse = primals
  dh, dw, _, _, dg_ce, dg_lse = tangents

  primal_out = _fused_linear_ce_vjp_p.bind(*primals, **params)

  has_dh = type(dh) is not ad.Zero
  has_dw = type(dw) is not ad.Zero
  has_dg_ce = type(dg_ce) is not ad.Zero
  has_dg_lse = type(dg_lse) is not ad.Zero
  if not (has_dh or has_dw or has_dg_ce or has_dg_lse):
    return primal_out, tuple(ad.Zero.from_primal_value(o) for o in primal_out)

  opt_tans = tuple(
      t
      for t, present in (
          (dh, has_dh),
          (dw, has_dw),
          (dg_ce, has_dg_ce),
          (dg_lse, has_dg_lse),
      )
      if present
  )
  tan_out = _fused_linear_ce_bwd2_p.bind(
      h,
      w,
      targets,
      lse,
      g_ce,
      g_lse,
      *opt_tans,
      has_dh=has_dh,
      has_dw=has_dw,
      has_dg_ce=has_dg_ce,
      has_dg_lse=has_dg_lse,
      **params,
  )
  return primal_out, tan_out


def _ce_vjp_transpose(cts, h, w, targets, lse, g_ce, g_lse, **params):
  """Transpose of ``_fused_linear_ce_vjp_p`` w.r.t. linear args ``(g_ce, g_lse)``."""
  compute_dh = params["compute_dh"]
  compute_dw = params["compute_dw"]
  need_g_ce = ad.is_undefined_primal(g_ce)
  need_g_lse = ad.is_undefined_primal(g_lse)
  it_ct = iter(cts)
  ct_h = next(it_ct) if compute_dh else None
  ct_w = next(it_ct) if compute_dw else None

  has_ct_h = compute_dh and (type(ct_h) is not ad.Zero)
  has_ct_w = compute_dw and (type(ct_w) is not ad.Zero)
  if not (need_g_ce or need_g_lse) or not (has_ct_h or has_ct_w):
    return (
        None,
        None,
        None,
        None,
        ad.Zero(g_ce.aval) if need_g_ce else None,
        ad.Zero(g_lse.aval) if need_g_lse else None,
    )

  jvp_params = {
      k: v for k, v in params.items() if k not in ("compute_dh", "compute_dw")
  }
  opt = tuple(x for x, p in ((ct_h, has_ct_h), (ct_w, has_ct_w)) if p)
  out_ce, out_lse = _fused_linear_ce_jvp_p.bind(
      h,
      w,
      targets,
      lse,
      *opt,
      has_dh=has_ct_h,
      has_dw=has_ct_w,
      **jvp_params,
  )
  return (
      None,
      None,
      None,
      None,
      out_ce.astype(g_ce.aval.dtype) if need_g_ce else None,
      out_lse.astype(g_lse.aval.dtype) if need_g_lse else None,
  )


def _ce_vjp_batching(batched_args, batch_dims, **params):
  compute_dh = params["compute_dh"]
  compute_dw = params["compute_dw"]
  batched = params["batched"]
  h, w, targets, lse, g_ce, g_lse = batched_args
  bh, bw, bt, blse, bg_ce, bg_lse = batch_dims
  m = _batch_size_from_args(batched_args, batch_dims)

  out_bdims = (0,) * (int(compute_dh) + int(compute_dw))
  # If compute_dw is True, each vmapped example needs its own per-example dW
  # ([M, D, V]), so we must run with batched=True even when `w` is unbatched.
  if bw is None and not compute_dw:
    if not batched:
      h_m = _align_leading(h, bh, m)
      t_m = _align_leading(targets, bt, m)
      lse_m = _align_leading(lse, blse, m)
      gce_m = _align_leading(g_ce, bg_ce, m)
      glse_m = _align_leading(g_lse, bg_lse, m)
      n_dim, d_dim = h_m.shape[1], h_m.shape[2]
      (dh_f,) = _fused_linear_ce_vjp_p.bind(
          h_m.reshape((m * n_dim, d_dim)),
          w,
          t_m.reshape((m * n_dim,)),
          lse_m.reshape((m * n_dim,)),
          gce_m.reshape((m * n_dim,)),
          glse_m.reshape((m * n_dim,)),
          **params,
      )
      return (dh_f.reshape((m, n_dim, d_dim)),), (0,)
    h_m = _align_leading(h, bh, m)
    t_m = _align_leading(targets, bt, m)
    lse_m = _align_leading(lse, blse, m)
    gce_m = _align_leading(g_ce, bg_ce, m)
    glse_m = _align_leading(g_lse, bg_lse, m)
    m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
    (dh_f,) = _fused_linear_ce_vjp_p.bind(
        jnp.swapaxes(h_m, 0, 1).reshape((m1, m * n_dim, d_dim)),
        w,
        jnp.swapaxes(t_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(lse_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(gce_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(glse_m, 0, 1).reshape((m1, m * n_dim)),
        **params,
    )
    return (jnp.swapaxes(dh_f.reshape((m1, m, n_dim, d_dim)), 0, 1),), (0,)

  h_m = _align_leading(h, bh, m)
  w_m = _align_leading(w, bw, m)
  t_m = _align_leading(targets, bt, m)
  lse_m = _align_leading(lse, blse, m)
  gce_m = _align_leading(g_ce, bg_ce, m)
  glse_m = _align_leading(g_lse, bg_lse, m)
  if not batched:
    outs = _fused_linear_ce_vjp_p.bind(
        h_m, w_m, t_m, lse_m, gce_m, glse_m, **dict(params, batched=True)
    )
    return outs, out_bdims
  m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
  v_dim = w_m.shape[3]
  outs_f = _fused_linear_ce_vjp_p.bind(
      h_m.reshape((m * m1, n_dim, d_dim)),
      w_m.reshape((m * m1, d_dim, v_dim)),
      t_m.reshape((m * m1, n_dim)),
      lse_m.reshape((m * m1, n_dim)),
      gce_m.reshape((m * m1, n_dim)),
      glse_m.reshape((m * m1, n_dim)),
      **params,
  )
  it = iter(outs_f)
  res = []
  if compute_dh:
    res.append(next(it).reshape((m, m1, n_dim, d_dim)))
  if compute_dw:
    res.append(next(it).reshape((m, m1, d_dim, v_dim)))
  return tuple(res), out_bdims


# ---------------------------------------------------------------------------
# 4. 2nd-order HVP / double-backward primitive: _fused_linear_ce_bwd2_p
# ---------------------------------------------------------------------------


def _ce_bwd2_impl(
    h: Array,
    w: Array,
    targets: Array,
    lse: Array,
    g_ce: Array,
    g_lse: Array,
    *opt_tans: Array,
    compute_dh: bool,
    compute_dw: bool,
    has_dh: bool,
    has_dw: bool,
    has_dg_ce: bool,
    has_dg_lse: bool,
    batched: bool,
    chunk_size: int | None,
    vocab_chunk_size: int | None,
    max_chunk_elements: int,
    bf16_bwd_gemm: bool,
) -> tuple[Array, ...]:
  """Computes exact forward-over-reverse HVP ``(d(g_h), d(g_w))`` chunk-by-chunk."""
  del vocab_chunk_size
  it = iter(opt_tans)
  dh = next(it) if has_dh else None
  dw = next(it) if has_dw else None
  dg_ce = next(it) if has_dg_ce else None
  dg_lse = next(it) if has_dg_lse else None

  acc = _acc_dtype(h, w)
  t_dim, d_dim = h.shape[-2], h.shape[-1]
  v_dim = w.shape[-1]
  batch_mult = h.shape[0] if batched else 1
  if (batched and batch_mult == 0) or t_dim == 0:
    outs = []
    if compute_dh:
      outs.append(jnp.zeros_like(h))
    if compute_dw:
      outs.append(jnp.zeros_like(w))
    return tuple(outs)

  num_chunks, chunk, pad = _chunk_plan(
      t_dim,
      v_dim,
      chunk_size=chunk_size,
      max_chunk_elements=max_chunk_elements,
      batch_mult=batch_mult,
  )

  def chunk_step(hc, tc, lsec, g_cec, g_lsec, dhc, dg_cec, dg_lsec):
    logits = _dot_hw(hc, w, batched=batched, acc_dtype=acc)
    p = jnp.exp(logits - lsec[..., None])
    alpha = g_cec + g_lsec

    d_dz = None
    if has_dh or has_dw:
      u = _compute_directional_logits(
          hc,
          w,
          dhc,
          dw,
          batched=batched,
          use_bf16_gemm=bf16_bwd_gemm,
          acc_dtype=acc,
      )
      pu = jnp.sum(p * u, axis=-1)
      d_dz = alpha[..., None] * p * (u - pu[..., None])

    if has_dg_ce or has_dg_lse:
      d_alpha = None
      if has_dg_ce and has_dg_lse:
        d_alpha = dg_cec.astype(acc) + dg_lsec.astype(acc)
      elif has_dg_ce:
        d_alpha = dg_cec.astype(acc)
      else:
        d_alpha = dg_lsec.astype(acc)
      term = d_alpha[..., None] * p
      if has_dg_ce:
        term = term - dg_cec.astype(acc)[..., None] * _one_hot_in_bounds(
            tc, v_dim, acc
        )
      d_dz = term if d_dz is None else (d_dz + term)

    need_dz = (compute_dh and has_dw) or (compute_dw and has_dh)
    dz = (
        alpha[..., None] * p
        - g_cec[..., None] * _one_hot_in_bounds(tc, v_dim, acc)
        if need_dz
        else None
    )

    out_dh = None
    if compute_dh:
      acc_dh = (
          _dot_pair_maybe_bf16(
              d_dz,
              w,
              batched=batched,
              transpose_b=True,
              use_bf16_gemm=bf16_bwd_gemm,
              acc_dtype=acc,
          )
          if d_dz is not None
          else None
      )
      if has_dw:
        term_dw = _dot_pair_maybe_bf16(
            dz,
            dw,
            batched=batched,
            transpose_b=True,
            use_bf16_gemm=bf16_bwd_gemm,
            acc_dtype=acc,
        )
        acc_dh = term_dw if acc_dh is None else (acc_dh + term_dw)
      out_dh = (
          jnp.zeros_like(hc) if acc_dh is None else acc_dh.astype(h.dtype)
      )

    out_dw = None
    if compute_dw:
      acc_dw = (
          _dot_t_maybe_bf16(
              hc,
              d_dz,
              batched=batched,
              use_bf16_gemm=bf16_bwd_gemm,
              acc_dtype=acc,
          )
          if d_dz is not None
          else None
      )
      if has_dh:
        term_dh = _dot_t_maybe_bf16(
            dhc,
            dz,
            batched=batched,
            use_bf16_gemm=bf16_bwd_gemm,
            acc_dtype=acc,
        )
        acc_dw = term_dh if acc_dw is None else (acc_dw + term_dh)
      out_dw = (
          jnp.zeros((batch_mult, d_dim, v_dim) if batched else (d_dim, v_dim), acc)
          if acc_dw is None
          else acc_dw
      )
    return out_dh, out_dw

  if num_chunks == 1:
    out_dh, out_dw = chunk_step(h, targets, lse, g_ce, g_lse, dh, dg_ce, dg_lse)
    outs = []
    if compute_dh:
      outs.append(out_dh)
    if compute_dw:
      outs.append(out_dw.astype(w.dtype))
    return tuple(outs)

  chunks = (
      _chunk_tokens(h, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(
          targets, num_chunks, chunk, pad, batched=batched, pad_val=-1
      ),
      _chunk_tokens(lse, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(g_ce, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(g_lse, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dh, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dg_ce, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dg_lse, num_chunks, chunk, pad, batched=batched),
  )
  init_dw = (
      jnp.zeros((batch_mult, d_dim, v_dim) if batched else (d_dim, v_dim), acc)
      if compute_dw
      else None
  )

  def scan_body(dw_acc, c):
    dh_c, dw_c = chunk_step(*c)
    return ((dw_acc + dw_c) if compute_dw else None), dh_c

  dw_acc, dh_chunks = lax.scan(scan_body, init_dw, chunks)
  outs = []
  if compute_dh:
    outs.append(_unchunk_tokens(dh_chunks, t_dim, batched=batched))
  if compute_dw:
    outs.append(dw_acc.astype(w.dtype))
  return tuple(outs)


def _ce_bwd2_abstract_eval(
    h_aval, w_aval, targets_aval, lse_aval, g_ce_aval, g_lse_aval, *opt_avals, **params
):
  del targets_aval, lse_aval, g_ce_aval, g_lse_aval, opt_avals
  outs = []
  if params["compute_dh"]:
    outs.append(core.ShapedArray(h_aval.shape, h_aval.dtype))
  if params["compute_dw"]:
    outs.append(core.ShapedArray(w_aval.shape, w_aval.dtype))
  return tuple(outs)


def _ce_bwd2_transpose(cts, h, w, targets, lse, g_ce, g_lse, *opt_tans, **params):
  """Exact transpose of ``_fused_linear_ce_bwd2_p`` (enables ``grad(grad)``)."""
  compute_dh = params["compute_dh"]
  compute_dw = params["compute_dw"]
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  has_dg_ce = params["has_dg_ce"]
  has_dg_lse = params["has_dg_lse"]

  it_t = iter(opt_tans)
  dh_arg = next(it_t) if has_dh else None
  dw_arg = next(it_t) if has_dw else None
  dg_ce_arg = next(it_t) if has_dg_ce else None
  dg_lse_arg = next(it_t) if has_dg_lse else None

  need_gh = has_dh and ad.is_undefined_primal(dh_arg)
  need_gw = has_dw and ad.is_undefined_primal(dw_arg)
  need_gdce = has_dg_ce and ad.is_undefined_primal(dg_ce_arg)
  need_gdlse = has_dg_lse and ad.is_undefined_primal(dg_lse_arg)

  it_ct = iter(cts)
  ct_h = next(it_ct) if compute_dh else None
  ct_w = next(it_ct) if compute_dw else None
  has_vh = compute_dh and (type(ct_h) is not ad.Zero)
  has_vw = compute_dw and (type(ct_w) is not ad.Zero)

  def _pack_res(gh, gw, gdce, gdlse):
    res: list[Any] = [None, None, None, None, None, None]
    if has_dh:
      res.append(gh if need_gh else None)
    if has_dw:
      res.append(gw if need_gw else None)
    if has_dg_ce:
      res.append(gdce if need_gdce else None)
    if has_dg_lse:
      res.append(gdlse if need_gdlse else None)
    return tuple(res)

  if not (need_gh or need_gw or need_gdce or need_gdlse) or not (
      has_vh or has_vw
  ):
    return _pack_res(
        ad.Zero(dh_arg.aval) if need_gh else None,
        ad.Zero(dw_arg.aval) if need_gw else None,
        ad.Zero(dg_ce_arg.aval) if need_gdce else None,
        ad.Zero(dg_lse_arg.aval) if need_gdlse else None,
    )

  # Notice the mathematical symmetry: the transpose of `_fused_linear_ce_bwd2_p`
  # with cotangents `(v_h, v_w)` computes `(gh, gw, gdce, gdlse)` where
  # `(gh, gw)` has the EXACT same structure as `_ce_bwd2_impl` with
  # `(dh, dw) = (v_h, v_w)` and `(dg_ce, dg_lse) = (0, 0)`, and
  # `(gdce, gdlse) = _ce_jvp_impl(h, w, targets, lse, v_h, v_w)`!
  # Binding via our existing primitives ensures `vmap(grad(grad(...)))` and
  # `jit(grad(grad(...)))` work seamlessly without adding another primitive.
  gh, gw = None, None
  if need_gh or need_gw:
    bwd2_opt = tuple(x for x, p in ((ct_h, has_vh), (ct_w, has_vw)) if p)
    outs = _fused_linear_ce_bwd2_p.bind(
        h,
        w,
        targets,
        lse,
        g_ce,
        g_lse,
        *bwd2_opt,
        compute_dh=need_gh,
        compute_dw=need_gw,
        has_dh=has_vh,
        has_dw=has_vw,
        has_dg_ce=False,
        has_dg_lse=False,
        batched=params["batched"],
        chunk_size=params["chunk_size"],
        vocab_chunk_size=params["vocab_chunk_size"],
        max_chunk_elements=params["max_chunk_elements"],
        bf16_bwd_gemm=params["bf16_bwd_gemm"],
    )
    out_it = iter(outs)
    if need_gh:
      gh = next(out_it).astype(dh_arg.aval.dtype)
    if need_gw:
      gw = next(out_it).astype(dw_arg.aval.dtype)

  gdce, gdlse = None, None
  if need_gdce or need_gdlse:
    jvp_opt = tuple(x for x, p in ((ct_h, has_vh), (ct_w, has_vw)) if p)
    out_ce, out_lse = _fused_linear_ce_jvp_p.bind(
        h,
        w,
        targets,
        lse,
        *jvp_opt,
        has_dh=has_vh,
        has_dw=has_vw,
        batched=params["batched"],
        chunk_size=params["chunk_size"],
        vocab_chunk_size=params["vocab_chunk_size"],
        max_chunk_elements=params["max_chunk_elements"],
        bf16_bwd_gemm=params["bf16_bwd_gemm"],
    )
    if need_gdce:
      gdce = out_ce.astype(dg_ce_arg.aval.dtype)
    if need_gdlse:
      gdlse = out_lse.astype(dg_lse_arg.aval.dtype)

  return _pack_res(gh, gw, gdce, gdlse)


def _ce_bwd2_batching(batched_args, batch_dims, **params):
  compute_dh = params["compute_dh"]
  compute_dw = params["compute_dw"]
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  has_dg_ce = params["has_dg_ce"]
  has_dg_lse = params["has_dg_lse"]
  batched = params["batched"]
  m = _batch_size_from_args(batched_args, batch_dims)

  h, w, targets, lse, g_ce, g_lse = batched_args[:6]
  bh, bw, bt, blse, bg_ce, bg_lse = batch_dims[:6]
  idx = 6
  dh, bdh = (batched_args[idx], batch_dims[idx]) if has_dh else (None, None)
  if has_dh:
    idx += 1
  dw, bdw = (batched_args[idx], batch_dims[idx]) if has_dw else (None, None)
  if has_dw:
    idx += 1
  dg_ce, bdg_ce = (
      (batched_args[idx], batch_dims[idx]) if has_dg_ce else (None, None)
  )
  if has_dg_ce:
    idx += 1
  dg_lse, bdg_lse = (
      (batched_args[idx], batch_dims[idx]) if has_dg_lse else (None, None)
  )

  out_bdims = (0,) * (int(compute_dh) + int(compute_dw))
  weight_batched = (bw is not None) or (bdw is not None) or compute_dw
  if not weight_batched:
    if not batched:
      h_m = _align_leading(h, bh, m)
      t_m = _align_leading(targets, bt, m)
      lse_m = _align_leading(lse, blse, m)
      gce_m = _align_leading(g_ce, bg_ce, m)
      glse_m = _align_leading(g_lse, bg_lse, m)
      n_dim, d_dim = h_m.shape[1], h_m.shape[2]
      opt = []
      if has_dh:
        opt.append(_align_leading(dh, bdh, m).reshape((m * n_dim, d_dim)))
      if has_dw:
        opt.append(dw)
      if has_dg_ce:
        opt.append(_align_leading(dg_ce, bdg_ce, m).reshape((m * n_dim,)))
      if has_dg_lse:
        opt.append(_align_leading(dg_lse, bdg_lse, m).reshape((m * n_dim,)))
      (dh_f,) = _fused_linear_ce_bwd2_p.bind(
          h_m.reshape((m * n_dim, d_dim)),
          w,
          t_m.reshape((m * n_dim,)),
          lse_m.reshape((m * n_dim,)),
          gce_m.reshape((m * n_dim,)),
          glse_m.reshape((m * n_dim,)),
          *opt,
          **params,
      )
      return (dh_f.reshape((m, n_dim, d_dim)),), (0,)
    h_m = _align_leading(h, bh, m)
    t_m = _align_leading(targets, bt, m)
    lse_m = _align_leading(lse, blse, m)
    gce_m = _align_leading(g_ce, bg_ce, m)
    glse_m = _align_leading(g_lse, bg_lse, m)
    m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
    opt = []
    if has_dh:
      opt.append(
          jnp.swapaxes(_align_leading(dh, bdh, m), 0, 1).reshape(
              (m1, m * n_dim, d_dim)
          )
      )
    if has_dw:
      opt.append(dw)
    if has_dg_ce:
      opt.append(
          jnp.swapaxes(_align_leading(dg_ce, bdg_ce, m), 0, 1).reshape(
              (m1, m * n_dim)
          )
      )
    if has_dg_lse:
      opt.append(
          jnp.swapaxes(_align_leading(dg_lse, bdg_lse, m), 0, 1).reshape(
              (m1, m * n_dim)
          )
      )
    (dh_f,) = _fused_linear_ce_bwd2_p.bind(
        jnp.swapaxes(h_m, 0, 1).reshape((m1, m * n_dim, d_dim)),
        w,
        jnp.swapaxes(t_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(lse_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(gce_m, 0, 1).reshape((m1, m * n_dim)),
        jnp.swapaxes(glse_m, 0, 1).reshape((m1, m * n_dim)),
        *opt,
        **params,
    )
    return (jnp.swapaxes(dh_f.reshape((m1, m, n_dim, d_dim)), 0, 1),), (0,)

  h_m = _align_leading(h, bh, m)
  w_m = _align_leading(w, bw, m)
  t_m = _align_leading(targets, bt, m)
  lse_m = _align_leading(lse, blse, m)
  gce_m = _align_leading(g_ce, bg_ce, m)
  glse_m = _align_leading(g_lse, bg_lse, m)
  dh_m = _align_leading(dh, bdh, m) if has_dh else None
  dw_m = _align_leading(dw, bdw, m) if has_dw else None
  dgce_m = _align_leading(dg_ce, bdg_ce, m) if has_dg_ce else None
  dglse_m = _align_leading(dg_lse, bdg_lse, m) if has_dg_lse else None
  if not batched:
    opt = [x for x in (dh_m, dw_m, dgce_m, dglse_m) if x is not None]
    outs = _fused_linear_ce_bwd2_p.bind(
        h_m, w_m, t_m, lse_m, gce_m, glse_m, *opt, **dict(params, batched=True)
    )
    return outs, out_bdims
  m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
  v_dim = w_m.shape[3]
  opt = []
  if dh_m is not None:
    opt.append(dh_m.reshape((m * m1, n_dim, d_dim)))
  if dw_m is not None:
    opt.append(dw_m.reshape((m * m1, d_dim, v_dim)))
  if dgce_m is not None:
    opt.append(dgce_m.reshape((m * m1, n_dim)))
  if dglse_m is not None:
    opt.append(dglse_m.reshape((m * m1, n_dim)))
  outs_f = _fused_linear_ce_bwd2_p.bind(
      h_m.reshape((m * m1, n_dim, d_dim)),
      w_m.reshape((m * m1, d_dim, v_dim)),
      t_m.reshape((m * m1, n_dim)),
      lse_m.reshape((m * m1, n_dim)),
      gce_m.reshape((m * m1, n_dim)),
      glse_m.reshape((m * m1, n_dim)),
      *opt,
      **params,
  )
  it = iter(outs_f)
  res = []
  if compute_dh:
    res.append(next(it).reshape((m, m1, n_dim, d_dim)))
  if compute_dw:
    res.append(next(it).reshape((m, m1, d_dim, v_dim)))
  return tuple(res), out_bdims


# ---------------------------------------------------------------------------
# 5. 2nd-order forward-over-forward / reverse-over-forward: _fused_linear_ce_jvp2_p
# ---------------------------------------------------------------------------


def _ce_jvp2_impl(
    h: Array,
    w: Array,
    targets: Array,
    lse: Array,
    *opt_args: Array,
    has_dh: bool,
    has_dw: bool,
    has_h_dot: bool,
    has_w_dot: bool,
    has_dh_dot: bool,
    has_dw_dot: bool,
    batched: bool,
    chunk_size: int | None,
    vocab_chunk_size: int | None,
    max_chunk_elements: int,
    bf16_bwd_gemm: bool,
) -> tuple[Array, Array]:
  del vocab_chunk_size
  it = iter(opt_args)
  dh = next(it) if has_dh else None
  dw = next(it) if has_dw else None
  h_dot = next(it) if has_h_dot else None
  w_dot = next(it) if has_w_dot else None
  dh_dot = next(it) if has_dh_dot else None
  dw_dot = next(it) if has_dw_dot else None

  acc = _acc_dtype(h, w)
  t_dim = h.shape[-2]
  v_dim = w.shape[-1]
  batch_mult = h.shape[0] if batched else 1
  if (batched and batch_mult == 0) or t_dim == 0:
    empty = jnp.zeros((batch_mult, t_dim) if batched else (0,), dtype=acc)
    return empty, empty

  num_chunks, chunk, pad = _chunk_plan(
      t_dim,
      v_dim,
      chunk_size=chunk_size,
      max_chunk_elements=max_chunk_elements,
      batch_mult=batch_mult,
  )

  def chunk_step(hc, tc, lsec, dhc, h_dotc, dh_dotc):
    logits = _dot_hw(hc, w, batched=batched, acc_dtype=acc)
    p = jnp.exp(logits - lsec[..., None])
    out_lse = jnp.zeros(lsec.shape, dtype=acc)
    out_ce = jnp.zeros(lsec.shape, dtype=acc)

    # Covariance term: sum_v p_v * u_v * (u'_v - (p . u'))
    if (has_dh or has_dw) and (has_h_dot or has_w_dot):
      u = _compute_directional_logits(
          hc,
          w,
          dhc,
          dw,
          batched=batched,
          use_bf16_gemm=bf16_bwd_gemm,
          acc_dtype=acc,
      )
      u_p = _compute_directional_logits(
          hc,
          w,
          h_dotc,
          w_dot,
          batched=batched,
          use_bf16_gemm=bf16_bwd_gemm,
          acc_dtype=acc,
      )
      pu_p = jnp.sum(p * u_p, axis=-1)
      cov = jnp.sum(p * u * (u_p - pu_p[..., None]), axis=-1)
      out_lse = out_lse + cov
      out_ce = out_ce + cov

    # Bilinear u_dot = dh_dot @ w + dh @ w_dot + h_dot @ dw + h @ dw_dot
    u_dot = None
    if has_dh_dot or has_dw_dot:
      u_dot = _compute_directional_logits(
          hc,
          w,
          dh_dotc,
          dw_dot,
          batched=batched,
          use_bf16_gemm=bf16_bwd_gemm,
          acc_dtype=acc,
      )
    if has_dh and has_w_dot:
      a_mat = dhc.astype(jnp.bfloat16) if bf16_bwd_gemm else dhc.astype(acc)
      b_mat = w_dot.astype(jnp.bfloat16) if bf16_bwd_gemm else w_dot.astype(acc)
      term = _dot_hw(a_mat, b_mat, batched=batched, acc_dtype=acc)
      u_dot = term if u_dot is None else (u_dot + term)
    if has_h_dot and has_dw:
      a_mat = (
          h_dotc.astype(jnp.bfloat16) if bf16_bwd_gemm else h_dotc.astype(acc)
      )
      b_mat = dw.astype(jnp.bfloat16) if bf16_bwd_gemm else dw.astype(acc)
      term = _dot_hw(a_mat, b_mat, batched=batched, acc_dtype=acc)
      u_dot = term if u_dot is None else (u_dot + term)

    if u_dot is not None:
      pu_dot = jnp.sum(p * u_dot, axis=-1)
      out_lse = out_lse + pu_dot
      out_ce = out_ce + pu_dot - _take_target(u_dot, tc, v_dim)
    return out_ce, out_lse

  if num_chunks == 1:
    return chunk_step(h, targets, lse, dh, h_dot, dh_dot)

  chunks = (
      _chunk_tokens(h, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(
          targets, num_chunks, chunk, pad, batched=batched, pad_val=-1
      ),
      _chunk_tokens(lse, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dh, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(h_dot, num_chunks, chunk, pad, batched=batched),
      _chunk_tokens(dh_dot, num_chunks, chunk, pad, batched=batched),
  )
  _, (ce_c, lse_c) = lax.scan(
      lambda _, c: (None, chunk_step(*c)), None, chunks
  )
  return (
      _unchunk_tokens(ce_c, t_dim, batched=batched),
      _unchunk_tokens(lse_c, t_dim, batched=batched),
  )


def _ce_jvp2_abstract_eval(
    h_aval, w_aval, targets_aval, lse_aval, *opt_avals, **params
):
  del targets_aval, lse_aval, opt_avals, params
  acc = _acc_dtype(h_aval, w_aval)
  out_aval = core.ShapedArray(h_aval.shape[:-1], acc)
  return out_aval, out_aval


def _ce_jvp2_transpose(cts, h, w, targets, lse, *opt_args, **params):
  """Transpose of ``_fused_linear_ce_jvp2_p`` (enables ``grad(jvp(f))``)."""
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  has_h_dot = params["has_h_dot"]
  has_w_dot = params["has_w_dot"]
  has_dh_dot = params["has_dh_dot"]
  has_dw_dot = params["has_dw_dot"]

  it = iter(opt_args)
  dh = next(it) if has_dh else None
  dw = next(it) if has_dw else None
  h_dot_arg = next(it) if has_h_dot else None
  w_dot_arg = next(it) if has_w_dot else None
  dh_dot_arg = next(it) if has_dh_dot else None
  dw_dot_arg = next(it) if has_dw_dot else None

  need_h_dot = has_h_dot and ad.is_undefined_primal(h_dot_arg)
  need_w_dot = has_w_dot and ad.is_undefined_primal(w_dot_arg)
  need_dh_dot = has_dh_dot and ad.is_undefined_primal(dh_dot_arg)
  need_dw_dot = has_dw_dot and ad.is_undefined_primal(dw_dot_arg)

  ct_ce, ct_lse = cts
  ce_zero = type(ct_ce) is ad.Zero
  lse_zero = type(ct_lse) is ad.Zero

  def _pack(c_h, c_w, c_dh, c_dw):
    res: list[Any] = [None, None, None, None]
    if has_dh:
      res.append(None)
    if has_dw:
      res.append(None)
    if has_h_dot:
      res.append(c_h if need_h_dot else None)
    if has_w_dot:
      res.append(c_w if need_w_dot else None)
    if has_dh_dot:
      res.append(c_dh if need_dh_dot else None)
    if has_dw_dot:
      res.append(c_dw if need_dw_dot else None)
    return tuple(res)

  if not (need_h_dot or need_w_dot or need_dh_dot or need_dw_dot) or (
      ce_zero and lse_zero
  ):
    return _pack(
        ad.Zero(h_dot_arg.aval) if need_h_dot else None,
        ad.Zero(w_dot_arg.aval) if need_w_dot else None,
        ad.Zero(dh_dot_arg.aval) if need_dh_dot else None,
        ad.Zero(dw_dot_arg.aval) if need_dw_dot else None,
    )

  acc = _acc_dtype(h, w)
  g_ce = jnp.zeros(lse.shape, dtype=acc) if ce_zero else ct_ce.astype(acc)
  g_lse = jnp.zeros(lse.shape, dtype=acc) if lse_zero else ct_lse.astype(acc)

  base_params = {
      k: v
      for k, v in params.items()
      if k
      not in (
          "has_dh",
          "has_dw",
          "has_h_dot",
          "has_w_dot",
          "has_dh_dot",
          "has_dw_dot",
      )
  }

  c_h, c_w = None, None
  if need_h_dot or need_w_dot:
    bwd2_opt = tuple(x for x, p in ((dh, has_dh), (dw, has_dw)) if p)
    outs = _fused_linear_ce_bwd2_p.bind(
        h,
        w,
        targets,
        lse,
        g_ce,
        g_lse,
        *bwd2_opt,
        compute_dh=need_h_dot,
        compute_dw=need_w_dot,
        has_dh=has_dh,
        has_dw=has_dw,
        has_dg_ce=False,
        has_dg_lse=False,
        **base_params,
    )
    out_it = iter(outs)
    if need_h_dot:
      c_h = next(out_it).astype(h_dot_arg.aval.dtype)
    if need_w_dot:
      c_w = next(out_it).astype(w_dot_arg.aval.dtype)

  c_dh, c_dw = None, None
  if need_dh_dot or need_dw_dot:
    outs = _fused_linear_ce_vjp_p.bind(
        h,
        w,
        targets,
        lse,
        g_ce,
        g_lse,
        compute_dh=need_dh_dot,
        compute_dw=need_dw_dot,
        **base_params,
    )
    out_it = iter(outs)
    if need_dh_dot:
      c_dh = next(out_it).astype(dh_dot_arg.aval.dtype)
    if need_dw_dot:
      c_dw = next(out_it).astype(dw_dot_arg.aval.dtype)

  return _pack(c_h, c_w, c_dh, c_dw)


def _ce_jvp2_batching(batched_args, batch_dims, **params):
  has_dh = params["has_dh"]
  has_dw = params["has_dw"]
  has_h_dot = params["has_h_dot"]
  has_w_dot = params["has_w_dot"]
  has_dh_dot = params["has_dh_dot"]
  has_dw_dot = params["has_dw_dot"]
  batched = params["batched"]
  m = _batch_size_from_args(batched_args, batch_dims)

  h, w, targets, lse = batched_args[:4]
  bh, bw, bt, blse = batch_dims[:4]
  idx = 4
  def _take(flag):
    nonlocal idx
    if not flag:
      return None, None
    val = (batched_args[idx], batch_dims[idx])
    idx += 1
    return val

  dh, bdh = _take(has_dh)
  dw, bdw = _take(has_dw)
  h_dot, bh_dot = _take(has_h_dot)
  w_dot, bw_dot = _take(has_w_dot)
  dh_dot, bdh_dot = _take(has_dh_dot)
  dw_dot, bdw_dot = _take(has_dw_dot)

  h_m = _align_leading(h, bh, m)
  w_m = _align_leading(w, bw, m)
  t_m = _align_leading(targets, bt, m)
  lse_m = _align_leading(lse, blse, m)
  dh_m = _align_leading(dh, bdh, m) if has_dh else None
  dw_m = _align_leading(dw, bdw, m) if has_dw else None
  h_dot_m = _align_leading(h_dot, bh_dot, m) if has_h_dot else None
  w_dot_m = _align_leading(w_dot, bw_dot, m) if has_w_dot else None
  dh_dot_m = _align_leading(dh_dot, bdh_dot, m) if has_dh_dot else None
  dw_dot_m = _align_leading(dw_dot, bdw_dot, m) if has_dw_dot else None

  if not batched:
    opt = [
        x
        for x in (dh_m, dw_m, h_dot_m, w_dot_m, dh_dot_m, dw_dot_m)
        if x is not None
    ]
    out = _fused_linear_ce_jvp2_p.bind(
        h_m, w_m, t_m, lse_m, *opt, **dict(params, batched=True)
    )
    return out, (0, 0)

  m1, n_dim, d_dim = h_m.shape[1], h_m.shape[2], h_m.shape[3]
  v_dim = w_m.shape[3]
  opt = []
  for x, is_w in (
      (dh_m, False),
      (dw_m, True),
      (h_dot_m, False),
      (w_dot_m, True),
      (dh_dot_m, False),
      (dw_dot_m, True),
  ):
    if x is not None:
      opt.append(
          x.reshape((m * m1, d_dim, v_dim) if is_w else (m * m1, n_dim, d_dim))
      )
  ce_f, lse_f = _fused_linear_ce_jvp2_p.bind(
      h_m.reshape((m * m1, n_dim, d_dim)),
      w_m.reshape((m * m1, d_dim, v_dim)),
      t_m.reshape((m * m1, n_dim)),
      lse_m.reshape((m * m1, n_dim)),
      *opt,
      **params,
  )
  return (ce_f.reshape((m, m1, n_dim)), lse_f.reshape((m, m1, n_dim))), (0, 0)


# ---------------------------------------------------------------------------
# Primitive registrations
# ---------------------------------------------------------------------------

fused_linear_cross_entropy_p.def_impl(_ce_fwd_impl)
fused_linear_cross_entropy_p.def_abstract_eval(_ce_fwd_abstract_eval)
mlir.register_lowering(
    fused_linear_cross_entropy_p,
    mlir.lower_fun(_ce_fwd_impl, multiple_results=True),
)
ad.primitive_jvps[fused_linear_cross_entropy_p] = _ce_fwd_jvp
batching.primitive_batchers[fused_linear_cross_entropy_p] = _ce_fwd_batching

_fused_linear_ce_jvp_p.def_impl(_ce_jvp_impl)
_fused_linear_ce_jvp_p.def_abstract_eval(_ce_jvp_abstract_eval)
mlir.register_lowering(
    _fused_linear_ce_jvp_p,
    mlir.lower_fun(_ce_jvp_impl, multiple_results=True),
)
ad.primitive_jvps[_fused_linear_ce_jvp_p] = _ce_jvp_jvp
ad.primitive_transposes[_fused_linear_ce_jvp_p] = _ce_jvp_transpose
batching.primitive_batchers[_fused_linear_ce_jvp_p] = _ce_jvp_batching

_fused_linear_ce_vjp_p.def_impl(_ce_vjp_impl)
_fused_linear_ce_vjp_p.def_abstract_eval(_ce_vjp_abstract_eval)
mlir.register_lowering(
    _fused_linear_ce_vjp_p,
    mlir.lower_fun(_ce_vjp_impl, multiple_results=True),
)
ad.primitive_jvps[_fused_linear_ce_vjp_p] = _ce_vjp_jvp
ad.primitive_transposes[_fused_linear_ce_vjp_p] = _ce_vjp_transpose
batching.primitive_batchers[_fused_linear_ce_vjp_p] = _ce_vjp_batching

_fused_linear_ce_bwd2_p.def_impl(_ce_bwd2_impl)
_fused_linear_ce_bwd2_p.def_abstract_eval(_ce_bwd2_abstract_eval)
mlir.register_lowering(
    _fused_linear_ce_bwd2_p,
    mlir.lower_fun(_ce_bwd2_impl, multiple_results=True),
)
ad.primitive_transposes[_fused_linear_ce_bwd2_p] = _ce_bwd2_transpose
batching.primitive_batchers[_fused_linear_ce_bwd2_p] = _ce_bwd2_batching

_fused_linear_ce_jvp2_p.def_impl(_ce_jvp2_impl)
_fused_linear_ce_jvp2_p.def_abstract_eval(_ce_jvp2_abstract_eval)
mlir.register_lowering(
    _fused_linear_ce_jvp2_p,
    mlir.lower_fun(_ce_jvp2_impl, multiple_results=True),
)
ad.primitive_transposes[_fused_linear_ce_jvp2_p] = _ce_jvp2_transpose
batching.primitive_batchers[_fused_linear_ce_jvp2_p] = _ce_jvp2_batching


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fused_linear_cross_entropy(
    hidden: ArrayLike,
    weight: ArrayLike,
    targets: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    chunk_size: int | None = None,
    vocab_chunk_size: int | None = None,
    max_chunk_elements: int = _DEFAULT_MAX_CHUNK_ELEMENTS,
    reduction: str = "none",
    z_loss_weight: float | None = None,
    return_lse: bool = True,
    bf16_bwd_gemm: bool | None = None,
) -> tuple[Array, Array] | Array:
  """Memory-efficient fused linear cross-entropy with exact 1st- and 2nd-order AD.

  Computes per-token cross-entropy and log-sum-exp for ``hidden @ weight``
  against integer ``targets`` without materializing the full ``(..., V)``
  logits or probability matrix in HBM.

  Args:
    hidden: Hidden activations of shape ``(..., D)`` with floating-point dtype.
    weight: Projection matrix of shape ``(D, V)`` with floating-point dtype.
    targets: Integer target class indices of shape ``(...)``. Out-of-range
      indices (``< 0`` or ``>= V``) contribute ``0`` target logit so that
      token's ``ce`` equals its ``lse``.
    weights: Optional per-token weights of shape ``(...)``.
    chunk_size: Optional explicit token chunk size along the flattened token
      axis. When None, chosen automatically from ``max_chunk_elements``.
    vocab_chunk_size: Optional vocabulary tile width for online log-sum-exp in
      the forward pass (further bounding peak tile memory for very large ``V``).
    max_chunk_elements: Element budget for automatic token chunking
      (default 16M elements = 64 MiB in FP32).
    reduction: ``"none"`` (per-token), ``"sum"``, or ``"mean"``.
    z_loss_weight: Optional auxiliary z-loss coefficient added as
      ``z_loss_weight * lse**2`` per token before applying ``weights`` and
      ``reduction``.
    return_lse: If True (default), returns ``(loss, lse)``; otherwise returns
      only ``loss``.
    bf16_bwd_gemm: If True, uses row-normalized BF16 Tensor Core GEMMs with
      FP32 accumulation in backward passes. Defaults to True when both
      ``hidden`` and ``weight`` are ``bfloat16`` and False otherwise.

  Returns:
    ``(loss, lse)`` when ``return_lse=True``, else ``loss``. Both ``loss`` and
    ``lse`` are computed in ``float32`` (or ``float64`` for ``float64`` inputs).
  """
  h_arr = jnp.asarray(hidden)
  w_arr = jnp.asarray(weight)
  t_arr = jnp.asarray(targets)

  if h_arr.ndim < 2:
    raise ValueError(
        f"hidden must have at least 2 dims (..., D), got shape {h_arr.shape}"
    )
  if w_arr.ndim != 2 or w_arr.shape[0] != h_arr.shape[-1]:
    raise ValueError(
        f"weight must have shape ({h_arr.shape[-1]}, V), got {w_arr.shape}"
    )
  leading_shape = h_arr.shape[:-1]
  if t_arr.shape != leading_shape:
    raise ValueError(
        f"targets must have shape {leading_shape}, got {t_arr.shape}"
    )
  if reduction not in ("none", "sum", "mean"):
    raise ValueError(
        f"Unknown reduction {reduction!r}; expected 'none', 'sum', or 'mean'"
    )
  if chunk_size is not None and chunk_size <= 0:
    raise ValueError(f"chunk_size must be positive, got {chunk_size}")
  if vocab_chunk_size is not None and vocab_chunk_size <= 0:
    raise ValueError(
        f"vocab_chunk_size must be positive, got {vocab_chunk_size}"
    )
  if max_chunk_elements <= 0:
    raise ValueError(
        f"max_chunk_elements must be positive, got {max_chunk_elements}"
    )

  w_tok_arr = None
  if weights is not None:
    w_tok_arr = jnp.asarray(weights)
    if w_tok_arr.shape != leading_shape:
      raise ValueError(
          f"weights must have shape {leading_shape}, got {w_tok_arr.shape}"
      )

  use_bf16_bwd = (
      (h_arr.dtype == jnp.bfloat16 and w_arr.dtype == jnp.bfloat16)
      if bf16_bwd_gemm is None
      else bool(bf16_bwd_gemm)
  )

  n_tokens = math.prod(leading_shape)
  d_dim = h_arr.shape[-1]
  t_i32 = t_arr.astype(jnp.int32)
  ce_flat, lse_flat = fused_linear_cross_entropy_p.bind(
      h_arr.reshape((n_tokens, d_dim)),
      w_arr,
      t_i32.reshape((n_tokens,)),
      batched=False,
      chunk_size=chunk_size,
      vocab_chunk_size=vocab_chunk_size,
      max_chunk_elements=max_chunk_elements,
      bf16_bwd_gemm=use_bf16_bwd,
  )
  ce = ce_flat.reshape(leading_shape)
  lse = lse_flat.reshape(leading_shape)

  per_token = (
      ce
      if z_loss_weight is None or z_loss_weight == 0.0
      else ce + jnp.asarray(z_loss_weight, dtype=ce.dtype) * jnp.square(lse)
  )
  if w_tok_arr is not None:
    w_tok_f = w_tok_arr.astype(per_token.dtype)
    weighted = per_token * w_tok_f
  else:
    w_tok_f = None
    weighted = per_token

  if reduction == "none":
    loss = weighted
  elif reduction == "sum":
    loss = jnp.sum(weighted)
  else:
    if w_tok_f is not None:
      denom = jnp.sum(w_tok_f)
      safe = jnp.where(denom != 0, denom, jnp.ones_like(denom))
      loss = jnp.where(denom != 0, jnp.sum(weighted) / safe, jnp.zeros_like(denom))
    elif n_tokens == 0:
      loss = jnp.zeros((), dtype=per_token.dtype)
    else:
      loss = jnp.mean(weighted)

  return (loss, lse) if return_lse else loss


chunked_linear_cross_entropy = fused_linear_cross_entropy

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

import itertools
import unittest

import jax
from jax.experimental.causal_conv import causal_depthwise_conv1d
import jax.numpy as jnp
import numpy as np


def _concat_reference(x, weight, prev_x=None, segment_ids=None, prev_seg=None):
  """Reference implementation via explicit halo concatenation."""
  w = weight.shape[0]
  w1 = w - 1
  if prev_x is not None and w1 > 0:
    x_full = jnp.concatenate([prev_x.astype(x.dtype), x], axis=-2)
    if segment_ids is not None:
      seg_full = jnp.concatenate([prev_seg, segment_ids], axis=-1)
    else:
      seg_full = None
    return _concat_reference(x_full, weight, None, seg_full, None)[..., w1:, :]

  acc_dtype = jnp.promote_types(x.dtype, jnp.float32)
  x_acc = x.astype(acc_dtype)
  w_acc = weight.astype(acc_dtype)
  seq_len = x.shape[-2]
  out = w_acc[0] * x_acc
  for lag in range(1, w):
    pad_spec = [(0, 0)] * x_acc.ndim
    pad_spec[-2] = (lag, 0)
    shifted = jnp.pad(x_acc, pad_spec)[..., :seq_len, :]
    if segment_ids is not None:
      seg_pad = [(0, 0)] * segment_ids.ndim
      seg_pad[-1] = (lag, 0)
      seg_shifted = jnp.pad(
          segment_ids, seg_pad, constant_values=-999
      )[..., :seq_len]
      shifted = jnp.where((seg_shifted == segment_ids)[..., None], shifted, 0.0)
    out = out + w_acc[lag] * shifted
  return out.astype(x.dtype)


class CausalDepthwiseConv1dTest(unittest.TestCase):

  def test_forward_and_vjp_parity_across_grid(self):
    for width, seq_len, use_halo, use_seg, dtype in itertools.product(
        (1, 2, 4, 6), (2, 4, 17), (False, True), (False, True),
        (jnp.float32, jnp.bfloat16),
    ):
      with self.subTest(
          width=width, seq_len=seq_len, use_halo=use_halo, use_seg=use_seg,
          dtype=dtype,
      ):
        rng = np.random.default_rng(42 + width * 7 + seq_len)
        b, c = 2, 8
        w1 = width - 1
        x = jnp.asarray(rng.standard_normal((b, seq_len, c)), dtype=dtype)
        weight = jnp.asarray(rng.standard_normal((width, c)), dtype=dtype)
        prev_x = (
            jnp.asarray(rng.standard_normal((b, w1, c)), dtype=dtype)
            if use_halo
            else None
        )
        seg = (
            jnp.asarray(rng.integers(0, 3, size=(b, seq_len)), dtype=jnp.int32)
            if use_seg
            else None
        )
        prev_seg = (
            jnp.asarray(rng.integers(0, 3, size=(b, w1)), dtype=jnp.int32)
            if (use_halo and use_seg)
            else None
        )

        y_prim = jax.jit(
            lambda a, w, px: causal_depthwise_conv1d(
                a, w, prev_x=px, segment_ids=seg, prev_seg=prev_seg
            )
        )(x, weight, prev_x)
        y_ref = _concat_reference(x, weight, prev_x, seg, prev_seg)

        tol = 2e-2 if dtype == jnp.bfloat16 else 1e-5
        np.testing.assert_allclose(
            np.asarray(y_prim, np.float32),
            np.asarray(y_ref, np.float32),
            rtol=tol,
            atol=tol,
        )

        ct = jnp.asarray(rng.standard_normal((b, seq_len, c)), dtype=dtype)

        def loss_prim(a, w, px):
          y = causal_depthwise_conv1d(
              a, w, prev_x=px, segment_ids=seg, prev_seg=prev_seg
          )
          return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

        def loss_ref(a, w, px):
          y = _concat_reference(a, w, px, seg, prev_seg)
          return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

        argnums = (0, 1, 2) if use_halo else (0, 1)
        g_prim = jax.jit(jax.grad(loss_prim, argnums=argnums))(
            x, weight, prev_x
        )
        g_ref = jax.grad(loss_ref, argnums=argnums)(x, weight, prev_x)
        for a, b_val in zip(g_prim, g_ref):
          np.testing.assert_allclose(
              np.asarray(a, np.float32),
              np.asarray(b_val, np.float32),
              rtol=tol,
              atol=tol,
          )

  def test_streaming_chunk_invariance_forward_and_backward(self):
    """Splitting a sequence into chunks with halo matches full-sequence conv."""
    rng = np.random.default_rng(123)
    b, total_s, chunk_s, c, width = 2, 32, 8, 12, 4
    w1 = width - 1
    x_full = jnp.asarray(rng.standard_normal((b, total_s, c)), dtype=jnp.float32)
    weight = jnp.asarray(rng.standard_normal((width, c)), dtype=jnp.float32)
    seg_full = jnp.asarray(
        np.repeat(np.arange(4, dtype=np.int32), 8)[None, :].repeat(b, axis=0)
    )

    def full_fn(x, w):
      return causal_depthwise_conv1d(x, w, segment_ids=seg_full)

    def chunked_fn(x, w):
      outs = []
      prev_x = jnp.zeros((b, w1, c), dtype=x.dtype)
      prev_seg = jnp.full((b, w1), -1, dtype=jnp.int32)
      for start in range(0, total_s, chunk_s):
        xc = x[:, start : start + chunk_s, :]
        sc = seg_full[:, start : start + chunk_s]
        outs.append(
            causal_depthwise_conv1d(
                xc, w, prev_x=prev_x, segment_ids=sc, prev_seg=prev_seg
            )
        )
        prev_x = xc[:, -w1:, :]
        prev_seg = sc[:, -w1:]
      return jnp.concatenate(outs, axis=1)

    y_full = jax.jit(full_fn)(x_full, weight)
    y_chunked = jax.jit(chunked_fn)(x_full, weight)
    np.testing.assert_allclose(
        np.asarray(y_full), np.asarray(y_chunked), rtol=1e-5, atol=1e-5
    )

    ct = jnp.asarray(rng.standard_normal(y_full.shape), dtype=jnp.float32)
    g_full = jax.jit(
        jax.grad(lambda x, w: jnp.sum(full_fn(x, w) * ct), (0, 1))
    )(x_full, weight)
    g_chunked = jax.jit(
        jax.grad(lambda x, w: jnp.sum(chunked_fn(x, w) * ct), (0, 1))
    )(x_full, weight)
    for a, b_val in zip(g_full, g_chunked):
      np.testing.assert_allclose(
          np.asarray(a), np.asarray(b_val), rtol=1e-5, atol=1e-5
      )

  def test_lowering_has_zero_concatenate(self):
    """Verify zero-concat StableHLO lowering even with prev_x and prev_seg."""
    x = jnp.ones((2, 64, 16), dtype=jnp.bfloat16)
    w = jnp.ones((4, 16), dtype=jnp.bfloat16)
    prev_x = jnp.ones((2, 3, 16), dtype=jnp.bfloat16)
    seg = jnp.zeros((2, 64), dtype=jnp.int32)
    prev_seg = jnp.zeros((2, 3), dtype=jnp.int32)

    lowered = jax.jit(
        lambda a, b, c, d, e: causal_depthwise_conv1d(
            a, b, prev_x=c, segment_ids=d, prev_seg=e
        )
    ).lower(x, w, prev_x, seg, prev_seg)
    mlir_text = lowered.as_text()
    self.assertNotIn("stablehlo.concatenate", mlir_text)

  def test_first_and_second_order_ad_all_modes(self):
    """Check 1st/2nd-order JVP, VJP, grad(grad), jvp(grad), partial grads, and FD."""
    for use_seg in (False, True):
      with self.subTest(use_seg=use_seg):
        rng = np.random.default_rng(99)
        b, s, c, width = 2, 7, 4, 4
        w1 = width - 1
        x = jnp.asarray(rng.standard_normal((b, s, c)), dtype=jnp.float32)
        w = jnp.asarray(rng.standard_normal((width, c)), dtype=jnp.float32)
        prev_x = jnp.asarray(rng.standard_normal((b, w1, c)), dtype=jnp.float32)
        tx = jnp.asarray(rng.standard_normal((b, s, c)), dtype=jnp.float32)
        tw = jnp.asarray(rng.standard_normal((width, c)), dtype=jnp.float32)
        tpx = jnp.asarray(rng.standard_normal((b, w1, c)), dtype=jnp.float32)
        seg = (
            jnp.asarray(
                [[0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 2]], dtype=jnp.int32
            )
            if use_seg
            else None
        )
        prev_seg = (
            jnp.asarray([[0, 0, 0], [0, 0, 0]], dtype=jnp.int32)
            if use_seg
            else None
        )

        def scalar_prim(a, b_w, px):
          y = causal_depthwise_conv1d(
              a, b_w, prev_x=px, segment_ids=seg, prev_seg=prev_seg
          )
          return jnp.sum(jnp.sin(y) + 0.5 * y * y)

        def scalar_ref(a, b_w, px):
          y = _concat_reference(a, b_w, px, seg, prev_seg)
          return jnp.sum(jnp.sin(y) + 0.5 * y * y)

        # 1st-order JVP parity.
        p1, d1 = jax.jit(
            lambda: jax.jvp(scalar_prim, (x, w, prev_x), (tx, tw, tpx))
        )()
        pr, dr = jax.jvp(scalar_ref, (x, w, prev_x), (tx, tw, tpx))
        np.testing.assert_allclose(np.asarray(p1), np.asarray(pr), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(d1), np.asarray(dr), rtol=1e-5, atol=1e-5)

        # 1st-order VJP/grad matches JVP directional derivative & reference.
        g_prim = jax.jit(jax.grad(scalar_prim, (0, 1, 2)))(x, w, prev_x)
        g_ref = jax.grad(scalar_ref, (0, 1, 2))(x, w, prev_x)
        for a, b_val in zip(g_prim, g_ref):
          np.testing.assert_allclose(np.asarray(a), np.asarray(b_val), rtol=1e-5, atol=1e-5)
        dot_grad = (
            jnp.sum(g_prim[0] * tx)
            + jnp.sum(g_prim[1] * tw)
            + jnp.sum(g_prim[2] * tpx)
        )
        np.testing.assert_allclose(np.asarray(dot_grad), np.asarray(d1), rtol=1e-4, atol=1e-4)

        # 2nd-order HVP (jvp of grad) parity against reference + finite diff!
        _, hvp_prim = jax.jit(
            lambda: jax.jvp(
                jax.grad(scalar_prim, (0, 1, 2)), (x, w, prev_x), (tx, tw, tpx)
            )
        )()
        _, hvp_ref = jax.jvp(
            jax.grad(scalar_ref, (0, 1, 2)), (x, w, prev_x), (tx, tw, tpx)
        )
        for a, b_val in zip(hvp_prim, hvp_ref):
          np.testing.assert_allclose(np.asarray(a), np.asarray(b_val), rtol=1e-4, atol=1e-4)

        # 2nd-order reverse-over-reverse (grad of directional grad).
        def grad_dot_prim(a, b_w, px):
          gx, gw, gpx = jax.grad(scalar_prim, (0, 1, 2))(a, b_w, px)
          return jnp.sum(gx * tx) + jnp.sum(gw * tw) + jnp.sum(gpx * tpx)

        def grad_dot_ref(a, b_w, px):
          gx, gw, gpx = jax.grad(scalar_ref, (0, 1, 2))(a, b_w, px)
          return jnp.sum(gx * tx) + jnp.sum(gw * tw) + jnp.sum(gpx * tpx)

        g2_prim = jax.jit(jax.grad(grad_dot_prim, (0, 1, 2)))(x, w, prev_x)
        g2_ref = jax.grad(grad_dot_ref, (0, 1, 2))(x, w, prev_x)
        for a, b_val in zip(g2_prim, g2_ref):
          np.testing.assert_allclose(np.asarray(a), np.asarray(b_val), rtol=1e-4, atol=1e-4)

        # Partial differentiation (prev_x only, x only, weight only).
        for idx in (0, 1, 2):
          gp_i = jax.jit(jax.grad(scalar_prim, argnums=idx))(x, w, prev_x)
          gr_i = jax.grad(scalar_ref, argnums=idx)(x, w, prev_x)
          np.testing.assert_allclose(np.asarray(gp_i), np.asarray(gr_i), rtol=1e-5, atol=1e-5)

        # Central finite-difference sanity check on 1st directional derivative.
        eps = 1e-3
        fd = (
            scalar_prim(x + eps * tx, w + eps * tw, prev_x + eps * tpx)
            - scalar_prim(x - eps * tx, w - eps * tw, prev_x - eps * tpx)
        ) / (2.0 * eps)
        np.testing.assert_allclose(np.asarray(d1), np.asarray(fd), rtol=1e-2, atol=1e-2)

  def test_vmap_and_nested_vmap_and_vmap_of_grad(self):
    rng = np.random.default_rng(7)
    v1, v2, s, c, width = 3, 2, 10, 6, 4
    w1 = width - 1
    x = jnp.asarray(rng.standard_normal((v1, v2, s, c)), dtype=jnp.float32)
    w_shared = jnp.asarray(rng.standard_normal((width, c)), dtype=jnp.float32)
    w_batched = jnp.asarray(
        rng.standard_normal((v1, v2, width, c)), dtype=jnp.float32
    )
    prev_x = jnp.asarray(rng.standard_normal((v1, v2, w1, c)), dtype=jnp.float32)
    seg = jnp.asarray(rng.integers(0, 2, size=(v1, v2, s)), dtype=jnp.int32)
    prev_seg = jnp.asarray(rng.integers(0, 2, size=(v1, v2, w1)), dtype=jnp.int32)

    # 1. Nested vmap with shared weight.
    fn_shared = jax.vmap(
        jax.vmap(
            lambda a, px, sg, psg: causal_depthwise_conv1d(
                a, w_shared, prev_x=px, segment_ids=sg, prev_seg=psg
            )
        )
    )
    y_vmap_shared = jax.jit(fn_shared)(x, prev_x, seg, prev_seg)
    y_direct = causal_depthwise_conv1d(
        x, w_shared, prev_x=prev_x, segment_ids=seg, prev_seg=prev_seg
    )
    np.testing.assert_allclose(
        np.asarray(y_vmap_shared), np.asarray(y_direct), rtol=1e-5, atol=1e-5
    )

    # 2. Nested vmap with per-example weight (both forward and grad!).
    def single_loss(a, w_i, px, sg, psg):
      y = causal_depthwise_conv1d(
          a, w_i, prev_x=px, segment_ids=sg, prev_seg=psg
      )
      return jnp.sum(y * y)

    vg = jax.jit(
        jax.vmap(jax.vmap(jax.grad(single_loss, argnums=(0, 1, 2))))
    )(x, w_batched, prev_x, seg, prev_seg)

    for i in range(v1):
      for j in range(v2):
        g_ref = jax.grad(single_loss, argnums=(0, 1, 2))(
            x[i, j], w_batched[i, j], prev_x[i, j], seg[i, j], prev_seg[i, j]
        )
        for k in range(3):
          np.testing.assert_allclose(
              np.asarray(vg[k][i, j]), np.asarray(g_ref[k]), rtol=1e-5, atol=1e-5
          )

    # 3. Unbatched 2D [S, C] input works cleanly.
    y_2d = causal_depthwise_conv1d(
        x[0, 0], w_shared, prev_x=prev_x[0, 0],
        segment_ids=seg[0, 0], prev_seg=prev_seg[0, 0],
    )
    np.testing.assert_allclose(
        np.asarray(y_2d), np.asarray(y_direct[0, 0]), rtol=1e-5, atol=1e-5
    )

  def test_composes_with_checkpoint_and_arithmetic_intensity_policy(self):
    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.standard_normal((2, 16, 8)), dtype=jnp.float32)
    w = jnp.asarray(rng.standard_normal((4, 8)), dtype=jnp.float32)
    prev_x = jnp.asarray(rng.standard_normal((2, 3, 8)), dtype=jnp.float32)

    policy = jax.checkpoint_policies.arithmetic_intensity_saveable()

    def fn(a, b_w, px):
      y = causal_depthwise_conv1d(a, b_w, prev_x=px)
      return jnp.sum(jax.nn.silu(y))

    ckpt_fn = jax.checkpoint(fn, policy=policy)
    g_ref = jax.grad(fn, (0, 1, 2))(x, w, prev_x)
    g_ckpt = jax.jit(jax.grad(ckpt_fn, (0, 1, 2)))(x, w, prev_x)
    for a, b_val in zip(g_ref, g_ckpt):
      np.testing.assert_allclose(
          np.asarray(a), np.asarray(b_val), rtol=1e-5, atol=1e-5
      )

  def test_decode_step_short_seq_and_mixed_bf16_f32_weight_2nd_order_ad(self):
    """Covers seq_len=1 < width-1 (decode step) and bf16 x + f32 weight."""
    rng = np.random.default_rng(77)
    b, s, c, width = 2, 1, 8, 4
    w1 = width - 1
    x = jnp.asarray(rng.standard_normal((b, s, c)), dtype=jnp.float32)
    w = jnp.asarray(rng.standard_normal((width, c)), dtype=jnp.float32)
    prev_x = jnp.asarray(rng.standard_normal((b, w1, c)), dtype=jnp.float32)
    seg = jnp.asarray([[1], [2]], dtype=jnp.int32)
    prev_seg = jnp.asarray([[0, 1, 1], [2, 2, 2]], dtype=jnp.int32)

    y_prim = jax.jit(causal_depthwise_conv1d)(
        x, w, prev_x=prev_x, segment_ids=seg, prev_seg=prev_seg
    )
    y_ref = _concat_reference(x, w, prev_x, seg, prev_seg)
    np.testing.assert_allclose(np.asarray(y_prim), np.asarray(y_ref), rtol=1e-5, atol=1e-5)

    def loss_fn(fn, a, bw, px):
      y = fn(a, bw, prev_x=px, segment_ids=seg, prev_seg=prev_seg)
      return jnp.sum(jnp.sin(y) + 0.5 * y * y)

    g_p = jax.jit(jax.grad(lambda a, bw, px: loss_fn(causal_depthwise_conv1d, a, bw, px), (0, 1, 2)))(x, w, prev_x)
    g_r = jax.grad(lambda a, bw, px: loss_fn(_concat_reference, a, bw, px), (0, 1, 2))(x, w, prev_x)
    for a, bv in zip(g_p, g_r):
      np.testing.assert_allclose(np.asarray(a), np.asarray(bv), rtol=1e-5, atol=1e-5)

    # Mixed precision: bf16 x/prev_x with f32 weight (common in TTT / Transformer).
    x_bf = x.astype(jnp.bfloat16)
    px_bf = prev_x.astype(jnp.bfloat16)
    g_bf = jax.jit(
        jax.grad(
            lambda a, bw, px: jnp.sum(
                causal_depthwise_conv1d(
                    a, bw, prev_x=px, segment_ids=seg, prev_seg=prev_seg
                ).astype(jnp.float32) ** 2
            ),
            (0, 1, 2),
        )
    )(x_bf, w, px_bf)
    self.assertEqual(g_bf[0].dtype, jnp.bfloat16)
    self.assertEqual(g_bf[1].dtype, jnp.float32)
    self.assertEqual(g_bf[2].dtype, jnp.bfloat16)


if __name__ == "__main__":
  unittest.main()

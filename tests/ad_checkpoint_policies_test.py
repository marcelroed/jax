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

import unittest

import jax
from jax import ad_checkpoint
from jax import lax
from jax._src import ad_checkpoint as ad_cp
from jax._src import core
import jax.numpy as jnp
import numpy as np


class AdCheckpointPoliciesTest(unittest.TestCase):

  def test_custom_kernels_saveable_matches_kernel_primitives(self):
    policy = jax.checkpoint_policies.custom_kernels_saveable
    for name in (
        "pallas_call",
        "triton_kernel_call",
        "ffi_call",
        "custom_call",
        "cutlass_call_inner",
        "mosaic_gpu_call",
        "custom_vmap_call",
        "my_custom_kernel_call",
    ):
      self.assertTrue(policy(core.Primitive(name)), msg=name)

    for prim in (lax.add_p, lax.mul_p, lax.sin_p, lax.dot_general_p):
      self.assertFalse(policy(prim), msg=prim.name)

  def test_arithmetic_intensity_saveable_dot_and_conv_classification(self):
    policy = jax.checkpoint_policies.arithmetic_intensity_saveable(
        min_flops_per_byte=32.0,
        max_expansion_ratio=4.0,
        save_custom_kernels=True,
        save_names=("kda_out",),
    )

    # 1. Standard linear projection [4, 1024, 512] @ [512, 1536] (BF16):
    #    high AI (~351 FLOPs/byte) and low expansion (~2.2x) -> SAVE.
    x = core.ShapedArray((4, 1024, 512), jnp.bfloat16)
    w = core.ShapedArray((512, 1536), jnp.bfloat16)
    dnums_linear = (((2,), (0,)), ((), ()))
    self.assertTrue(
        policy(lax.dot_general_p, x, w, dimension_numbers=dnums_linear)
    )

    # 2. Batched TTT inner-loop projection [4, 1024, 192] @ [4, 192, 576] (BF16):
    #    high AI (~126 FLOPs/byte) and low expansion (~1.9x) -> SAVE.
    #    (dots_with_no_batch_dims_saveable misses this!)
    tx = core.ShapedArray((4, 1024, 192), jnp.bfloat16)
    tw = core.ShapedArray((4, 192, 576), jnp.bfloat16)
    dnums_batched = (((2,), (1,)), ((0,), (0,)))
    self.assertFalse(
        jax.checkpoint_policies.dots_with_no_batch_dims_saveable(
            lax.dot_general_p, tx, tw, dimension_numbers=dnums_batched
        )
    )
    self.assertTrue(
        policy(lax.dot_general_p, tx, tw, dimension_numbers=dnums_batched)
    )

    # 3. Unfused quadratic attention score matrix Q @ K^T:
    #    [4, 4, 2048, 64] @ [4, 4, 2048, 64] -> [4, 4, 2048, 2048] (F32).
    #    Output is 16x larger than inputs (> max_expansion_ratio=4.0) -> RECOMPUTE.
    q = core.ShapedArray((4, 4, 2048, 64), jnp.float32)
    k = core.ShapedArray((4, 4, 2048, 64), jnp.float32)
    dnums_attn = (((3,), (3,)), ((0, 1), (0, 1)))
    self.assertFalse(
        policy(lax.dot_general_p, q, k, dimension_numbers=dnums_attn)
    )

    # 4. Tiny KDA 16x16 block multiply (BF16): AI = 5.3 FLOPs/byte < 32 -> RECOMPUTE.
    a16 = core.ShapedArray((4, 4, 64, 16, 16), jnp.bfloat16)
    b16 = core.ShapedArray((4, 4, 64, 16, 16), jnp.bfloat16)
    dnums_kda = (((4,), (3,)), ((0, 1, 2), (0, 1, 2)))
    self.assertFalse(
        policy(lax.dot_general_p, a16, b16, dimension_numbers=dnums_kda)
    )

    # 5. Heavy 2D conv (3x3, C=128) -> SAVE, vs short depthwise 1D conv (W=4) -> RECOMPUTE.
    img = core.ShapedArray((4, 128, 32, 32), jnp.bfloat16)
    k2d = core.ShapedArray((128, 128, 3, 3), jnp.bfloat16)
    conv2d_params = dict(
        window_strides=(1, 1),
        padding=((1, 1), (1, 1)),
        lhs_dilation=(1, 1),
        rhs_dilation=(1, 1),
        dimension_numbers=lax.ConvDimensionNumbers(
            (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)
        ),
        feature_group_count=1,
        batch_group_count=1,
        precision=None,
        preferred_element_type=None,
    )
    self.assertTrue(
        policy(lax.conv_general_dilated_p, img, k2d, **conv2d_params)
    )

    seq = core.ShapedArray((4, 512, 1024), jnp.bfloat16)
    k1d_dw = core.ShapedArray((512, 1, 4), jnp.bfloat16)
    conv1d_dw_params = dict(
        window_strides=(1,),
        padding=((3, 0),),
        lhs_dilation=(1,),
        rhs_dilation=(1,),
        dimension_numbers=lax.ConvDimensionNumbers(
            (0, 1, 2), (0, 1, 2), (0, 1, 2)
        ),
        feature_group_count=512,
        batch_group_count=1,
        precision=None,
        preferred_element_type=None,
    )
    self.assertFalse(
        policy(lax.conv_general_dilated_p, seq, k1d_dw, **conv1d_dw_params)
    )

    # 6. Custom kernels and named checkpoints -> SAVE; pointwise -> RECOMPUTE.
    self.assertTrue(policy(core.Primitive("pallas_call")))
    self.assertTrue(policy(ad_cp.name_p, x, name="kda_out"))
    self.assertFalse(policy(ad_cp.name_p, x, name="other_name"))
    self.assertFalse(policy(lax.mul_p, x, x))
    self.assertFalse(policy(lax.logistic_p, x))

  def test_arithmetic_intensity_checkpoint_end_to_end_ad_and_vmap(self):
    policy = jax.checkpoint_policies.arithmetic_intensity_saveable(
        min_flops_per_byte=32.0,
        save_names=("saved_mid",),
    )

    def block(x, w1, w2):
      # High-AI batched GEMM: [B, 128, 128] @ [B, 128, 128] -> saved by policy.
      h = jnp.einsum("bti,bio->bto", x, w1)
      # Cheap pointwise nonlinearity -> recomputed by policy.
      h = jax.nn.silu(h) * 0.5 + h
      h = ad_checkpoint.checkpoint_name(h, "saved_mid")
      y = jnp.einsum("bti,bio->bto", h, w2)
      return jnp.sum(y * y)

    ckpt_block = jax.checkpoint(block, policy=policy)

    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((2, 128, 128)), dtype=jnp.float32) * 0.1
    w1 = jnp.asarray(rng.standard_normal((2, 128, 128)), dtype=jnp.float32) * 0.1
    w2 = jnp.asarray(rng.standard_normal((2, 128, 128)), dtype=jnp.float32) * 0.1

    # 1st-order grad matches uncheckpointed.
    g_ref = jax.jit(jax.grad(block, argnums=(0, 1, 2)))(x, w1, w2)
    g_ckpt = jax.jit(jax.grad(ckpt_block, argnums=(0, 1, 2)))(x, w1, w2)
    for a, b in zip(g_ref, g_ckpt):
      np.testing.assert_allclose(
          np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4
      )

    # 2nd-order AD (jvp of grad) matches uncheckpointed.
    tx = jnp.ones_like(x) * 0.01
    tw1 = jnp.ones_like(w1) * 0.01
    tw2 = jnp.ones_like(w2) * 0.01
    _, dg_ref = jax.jit(
        lambda: jax.jvp(
            jax.grad(block, argnums=(0, 1, 2)), (x, w1, w2), (tx, tw1, tw2)
        )
    )()
    _, dg_ckpt = jax.jit(
        lambda: jax.jvp(
            jax.grad(ckpt_block, argnums=(0, 1, 2)), (x, w1, w2), (tx, tw1, tw2)
        )
    )()
    for a, b in zip(dg_ref, dg_ckpt):
      np.testing.assert_allclose(
          np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4
      )

    # vmap over grad matches uncheckpointed.
    xv = jnp.stack([x, x * 0.5])
    w1v = jnp.stack([w1, w1 * 0.5])
    w2v = jnp.stack([w2, w2 * 0.5])
    vg_ref = jax.jit(jax.vmap(jax.grad(block, argnums=0)))(xv, w1v, w2v)
    vg_ckpt = jax.jit(jax.vmap(jax.grad(ckpt_block, argnums=0)))(xv, w1v, w2v)
    np.testing.assert_allclose(
        np.asarray(vg_ref), np.asarray(vg_ckpt), rtol=1e-4, atol=1e-4
    )

  def test_arithmetic_intensity_saves_batched_gemm_residual_in_jaxpr(self):
    policy = jax.checkpoint_policies.arithmetic_intensity_saveable(
        min_flops_per_byte=32.0,
    )

    def fn(x, w):
      h = jnp.einsum("bti,bio->bto", x, w)
      return jnp.sum(jax.nn.silu(h))

    # [2, 256, 256] @ [2, 256, 256] in F32 has AI = 2*256 / (3*4) = 42.7 >= 32.
    x = jnp.ones((2, 256, 256), dtype=jnp.float32)
    w = jnp.ones((2, 256, 256), dtype=jnp.float32)

    def count_dots(pol):
      f = jax.checkpoint(fn, policy=pol)
      jaxpr = jax.make_jaxpr(jax.grad(f, argnums=(0, 1)))(x, w)
      return str(jaxpr).count("dot_general")

    dots_ai = count_dots(policy)
    dots_no_batch = count_dots(
        jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    )
    self.assertLess(dots_ai, dots_no_batch)

  def test_default_policy_saves_ttt_dense_mlp_gate_up_and_fused_ce(self):
    from jax.experimental.fused_ce import fused_linear_cross_entropy, fused_linear_cross_entropy_p

    # Default policy (max_expansion_ratio=8.0) must:
    # 1. SAVE packed DenseMLP [w_gate, w_up] projection ([4*8192, 512] @ [512, 3072],
    #    BF16: AI ~433 FLOPs/B, expansion ~5.49x <= 8.0),
    # 2. RECOMPUTE unfused Q @ K^T ([4, 4, 2048, 64] @ [4, 4, 2048, 64], 16x > 8.0),
    # 3. RECOMPUTE unfused lm_head logits ([4*1024, 512] @ [512, 16384], 25.6x > 8.0),
    # 4. SAVE fused_linear_cross_entropy (tiny per-token (ce, lse) outputs, AI >> 32).
    policy = jax.checkpoint_policies.arithmetic_intensity_saveable()

    x_mlp = core.ShapedArray((32768, 512), jnp.bfloat16)
    w_gu = core.ShapedArray((512, 3072), jnp.bfloat16)
    dnums_2d = (((1,), (0,)), ((), ()))
    self.assertTrue(
        policy(lax.dot_general_p, x_mlp, w_gu, dimension_numbers=dnums_2d)
    )

    q = core.ShapedArray((4, 4, 2048, 64), jnp.float32)
    k = core.ShapedArray((4, 4, 2048, 64), jnp.float32)
    dnums_attn = (((3,), (3,)), ((0, 1), (0, 1)))
    self.assertFalse(
        policy(lax.dot_general_p, q, k, dimension_numbers=dnums_attn)
    )

    # Unfused lm_head logits: both chunked F32 logits ([4096, 512] @ [512, 16384]
    # -> f32, 12.8x) and full-seq BF16 logits ([32768, 512] @ [512, 16384], 21.3x)
    # exceed max_expansion_ratio=8.0 -> RECOMPUTE.
    h_lm = core.ShapedArray((4096, 512), jnp.bfloat16)
    w_lm = core.ShapedArray((512, 16384), jnp.bfloat16)
    self.assertFalse(
        policy(
            lax.dot_general_p,
            h_lm,
            w_lm,
            dimension_numbers=dnums_2d,
            preferred_element_type=jnp.float32,
        )
    )
    h_lm_full = core.ShapedArray((32768, 512), jnp.bfloat16)
    self.assertFalse(
        policy(lax.dot_general_p, h_lm_full, w_lm, dimension_numbers=dnums_2d)
    )

    t_lm = core.ShapedArray((4096,), jnp.int32)
    self.assertTrue(
        policy(fused_linear_cross_entropy_p, h_lm, w_lm, t_lm, batched=False)
    )

    # End-to-end checkpointed fused_linear_cross_entropy should NOT re-run the
    # forward primitive during backward (only 1 forward call in grad jaxpr).
    rng = np.random.default_rng(7)
    h = jnp.asarray(rng.standard_normal((128, 64)), jnp.float32) * 0.2
    w = jnp.asarray(rng.standard_normal((64, 512)), jnp.float32) * 0.2
    targets = jnp.asarray(rng.integers(0, 512, size=(128,)), jnp.int32)

    def ce_block(hh, ww):
      loss, _ = fused_linear_cross_entropy(hh, ww, targets, chunk_size=64, reduction="mean")
      return loss

    jaxpr_ai = jax.make_jaxpr(
        jax.grad(jax.checkpoint(ce_block, policy=policy), (0, 1))
    )(h, w)
    jaxpr_none = jax.make_jaxpr(
        jax.grad(
            jax.checkpoint(ce_block, policy=jax.checkpoint_policies.nothing_saveable),
            (0, 1),
        )
    )(h, w)
    self.assertEqual(str(jaxpr_ai).count("fused_linear_cross_entropy["), 1)
    self.assertEqual(str(jaxpr_none).count("fused_linear_cross_entropy["), 2)


if __name__ == "__main__":
  unittest.main()

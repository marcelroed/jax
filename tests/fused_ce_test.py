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

import re
import unittest

import jax
from jax.experimental.fused_ce import (
    chunked_linear_cross_entropy,
    fused_linear_cross_entropy,
    fused_linear_cross_entropy_p,
)
import jax.numpy as jnp
import numpy as np


def _ref_linear_ce(
    hidden,
    weight,
    targets,
    weights=None,
    *,
    reduction="none",
    z_loss_weight=None,
):
  """Unfused reference using standard einsum + log_softmax + take_along_axis."""
  h_f = hidden.astype(jnp.float32)
  w_f = weight.astype(jnp.float32)
  logits = jnp.einsum("...d,dv->...v", h_f, w_f)
  v_dim = w_f.shape[-1]
  lse = jax.nn.logsumexp(logits, axis=-1)
  in_b = (targets >= 0) & (targets < v_dim)
  safe_t = jnp.where(in_b, targets, 0)
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  picked_lp = jnp.take_along_axis(log_probs, safe_t[..., None], axis=-1)[..., 0]
  ce = jnp.where(in_b, -picked_lp, lse)

  per_token = ce if not z_loss_weight else ce + z_loss_weight * jnp.square(lse)
  weighted = (
      per_token if weights is None else per_token * weights.astype(jnp.float32)
  )
  if reduction == "none":
    loss = weighted
  elif reduction == "sum":
    loss = jnp.sum(weighted)
  else:
    if weights is not None:
      denom = jnp.sum(weights.astype(jnp.float32))
      safe = jnp.where(denom != 0, denom, 1.0)
      loss = jnp.where(denom != 0, jnp.sum(weighted) / safe, 0.0)
    else:
      loss = jnp.mean(weighted)
  return loss, lse


class FusedLinearCrossEntropyTest(unittest.TestCase):

  def _make_inputs(self, shape_h=(29, 16), v_dim=53, dtype=jnp.float32, seed=0):
    rng = np.random.default_rng(seed)
    h = jnp.asarray(rng.standard_normal(shape_h) * 0.5, dtype=dtype)
    w = jnp.asarray(
        rng.standard_normal((shape_h[-1], v_dim)) * 0.4, dtype=dtype
    )
    targets = jnp.asarray(
        rng.integers(0, v_dim, size=shape_h[:-1]), dtype=jnp.int32
    )
    weights = jnp.asarray(
        rng.uniform(0.2, 1.5, size=shape_h[:-1]), dtype=jnp.float32
    )
    return h, w, targets, weights

  def test_forward_parity_unchunked_chunked_and_online_vocab(self):
    h, w, targets, weights = self._make_inputs(shape_h=(3, 19, 24), v_dim=67)
    # Include out-of-range targets (-1 and V).
    targets = targets.at[0, 0].set(-1).at[2, -1].set(67)

    for reduction in ("none", "sum", "mean"):
      for z_w in (None, 1e-4):
        ref_loss, ref_lse = _ref_linear_ce(
            h, w, targets, weights, reduction=reduction, z_loss_weight=z_w
        )
        for chunk_size, vocab_chunk_size in (
            (None, None),
            (11, None),
            (11, 20),
            (None, 17),
        ):
          loss, lse = jax.jit(
              lambda hh, ww, tt, wt, cs=chunk_size, vs=vocab_chunk_size, r=reduction, zw=z_w: (
                  fused_linear_cross_entropy(
                      hh,
                      ww,
                      tt,
                      wt,
                      chunk_size=cs,
                      vocab_chunk_size=vs,
                      reduction=r,
                      z_loss_weight=zw,
                  )
              )
          )(h, w, targets, weights)
          np.testing.assert_allclose(
              np.asarray(loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5
          )
          np.testing.assert_allclose(
              np.asarray(lse), np.asarray(ref_lse), rtol=1e-5, atol=1e-5
          )

    # Alias and return_lse=False.
    only_loss = chunked_linear_cross_entropy(
        h, w, targets, weights, reduction="mean", return_lse=False
    )
    ref_mean, _ = _ref_linear_ce(h, w, targets, weights, reduction="mean")
    np.testing.assert_allclose(
        np.asarray(only_loss), np.asarray(ref_mean), rtol=1e-5, atol=1e-5
    )

  def test_first_order_jvp_and_grad_f32_exact(self):
    h, w, targets, weights = self._make_inputs(
        shape_h=(37, 20), v_dim=61, dtype=jnp.float32, seed=1
    )
    targets = targets.at[5].set(-1).at[17].set(61)

    def ref_fn(hh, ww, wt):
      loss, lse = _ref_linear_ce(
          hh, ww, targets, wt, reduction="mean", z_loss_weight=2e-3
      )
      return loss + 0.05 * jnp.mean(lse)

    def fused_fn(hh, ww, wt):
      loss, lse = fused_linear_cross_entropy(
          hh,
          ww,
          targets,
          wt,
          chunk_size=13,
          vocab_chunk_size=19,
          reduction="mean",
          z_loss_weight=2e-3,
      )
      return loss + 0.05 * jnp.mean(lse)

    # 1st-order grad w.r.t. (h, w, weights).
    g_ref = jax.jit(jax.grad(ref_fn, argnums=(0, 1, 2)))(h, w, weights)
    g_fused = jax.jit(jax.grad(fused_fn, argnums=(0, 1, 2)))(h, w, weights)
    for a, b in zip(g_ref, g_fused):
      max_abs = float(jnp.max(jnp.abs(a - b)))
      self.assertLess(max_abs, 1e-4)

    # 1st-order JVP w.r.t. (h, w, weights).
    rng = np.random.default_rng(2)
    th = jnp.asarray(rng.standard_normal(h.shape) * 0.2, jnp.float32)
    tw = jnp.asarray(rng.standard_normal(w.shape) * 0.2, jnp.float32)
    twt = jnp.asarray(rng.standard_normal(weights.shape) * 0.2, jnp.float32)
    p_ref, t_ref = jax.jit(
        lambda: jax.jvp(ref_fn, (h, w, weights), (th, tw, twt))
    )()
    p_fus, t_fus = jax.jit(
        lambda: jax.jvp(fused_fn, (h, w, weights), (th, tw, twt))
    )()
    self.assertLess(float(jnp.abs(p_ref - p_fus)), 1e-5)
    self.assertLess(float(jnp.abs(t_ref - t_fus)), 1e-4)

    # Partial grad: only h (skip dW) and only w (skip dh).
    gh_only = jax.jit(jax.grad(fused_fn, argnums=0))(h, w, weights)
    gw_only = jax.jit(jax.grad(fused_fn, argnums=1))(h, w, weights)
    self.assertLess(float(jnp.max(jnp.abs(gh_only - g_ref[0]))), 1e-4)
    self.assertLess(float(jnp.max(jnp.abs(gw_only - g_ref[1]))), 1e-4)

  def test_second_order_hvp_and_grad_of_grad_f32_exact(self):
    h, w, targets, weights = self._make_inputs(
        shape_h=(25, 16), v_dim=43, dtype=jnp.float32, seed=3
    )
    targets = targets.at[0].set(-1).at[12].set(43)

    def ref_loss(hh, ww, wt):
      loss, _ = _ref_linear_ce(
          hh, ww, targets, wt, reduction="mean", z_loss_weight=1e-3
      )
      return loss

    def fused_loss(hh, ww, wt):
      loss, _ = fused_linear_cross_entropy(
          hh,
          ww,
          targets,
          wt,
          chunk_size=9,
          vocab_chunk_size=15,
          reduction="mean",
          z_loss_weight=1e-3,
      )
      return loss

    rng = np.random.default_rng(4)
    th = jnp.asarray(rng.standard_normal(h.shape) * 0.3, jnp.float32)
    tw = jnp.asarray(rng.standard_normal(w.shape) * 0.3, jnp.float32)
    twt = jnp.asarray(rng.standard_normal(weights.shape) * 0.3, jnp.float32)

    # 1. Forward-over-reverse HVP: jvp(grad(loss)).
    g_ref, hvp_ref = jax.jit(
        lambda: jax.jvp(
            jax.grad(ref_loss, argnums=(0, 1, 2)),
            (h, w, weights),
            (th, tw, twt),
        )
    )()
    g_fus, hvp_fus = jax.jit(
        lambda: jax.jvp(
            jax.grad(fused_loss, argnums=(0, 1, 2)),
            (h, w, weights),
            (th, tw, twt),
        )
    )()
    for a, b in zip(g_ref, g_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)
    for a, b in zip(hvp_ref, hvp_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

    # 2. Reverse-over-reverse (TTT meta-gradient pattern):
    #    inner step updates `h` and `w` via 1st-order grad, then outer grad
    #    differentiates through the inner gradient step!
    def make_meta_loss(loss_fn):
      def meta(hh, ww, wt):
        gh, gw = jax.grad(loss_fn, argnums=(0, 1))(hh, ww, wt)
        h_new = hh - 0.1 * gh
        w_new = ww - 0.1 * gw
        return loss_fn(h_new, w_new, wt)

      return meta

    meta_ref = jax.jit(
        jax.grad(make_meta_loss(ref_loss), argnums=(0, 1, 2))
    )(h, w, weights)
    meta_fus = jax.jit(
        jax.grad(make_meta_loss(fused_loss), argnums=(0, 1, 2))
    )(h, w, weights)
    for a, b in zip(meta_ref, meta_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

    # 3. Reverse-over-forward HVP: grad(jvp(loss)).
    def make_rof(loss_fn):
      def rof(hh, ww):
        _, tan = jax.jvp(
            lambda x, y: loss_fn(x, y, weights), (hh, ww), (th, tw)
        )
        return tan

      return rof

    rof_ref = jax.jit(jax.grad(make_rof(ref_loss), argnums=(0, 1)))(h, w)
    rof_fus = jax.jit(jax.grad(make_rof(fused_loss), argnums=(0, 1)))(h, w)
    for a, b in zip(rof_ref, rof_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

  def test_bf16_parity_and_extreme_scales(self):
    h, w, targets, weights = self._make_inputs(
        shape_h=(32, 32), v_dim=64, dtype=jnp.bfloat16, seed=5
    )

    def ref_fn(hh, ww, wt):
      loss, _ = _ref_linear_ce(hh, ww, targets, wt, reduction="mean")
      return loss

    def fused_fn(hh, ww, wt):
      loss, _ = fused_linear_cross_entropy(
          hh, ww, targets, wt, chunk_size=16, reduction="mean"
      )
      return loss

    # Normal scale parity (forward, 1st-order grad, 2nd-order HVP & meta-grad).
    ref_v = ref_fn(h, w, weights)
    fus_v = jax.jit(fused_fn)(h, w, weights)
    np.testing.assert_allclose(
        np.asarray(fus_v), np.asarray(ref_v), rtol=1e-2, atol=1e-2
    )

    g_ref = jax.grad(ref_fn, argnums=(0, 1))(h, w, weights)
    g_fus = jax.jit(jax.grad(fused_fn, argnums=(0, 1)))(h, w, weights)
    for a, b in zip(g_ref, g_fus):
      np.testing.assert_allclose(
          np.asarray(b, np.float32),
          np.asarray(a, np.float32),
          rtol=5e-2,
          atol=5e-3,
      )

    # 2nd-order TTT meta-gradient in bf16.
    def meta(fn):
      def inner(hh, ww):
        gh = jax.grad(fn, argnums=0)(hh, ww, weights)
        return fn((hh - 0.1 * gh).astype(jnp.bfloat16), ww, weights)

      return inner

    m_ref = jax.grad(meta(ref_fn), argnums=(0, 1))(h, w)
    m_fus = jax.jit(jax.grad(meta(fused_fn), argnums=(0, 1)))(h, w)
    for a, b in zip(m_ref, m_fus):
      np.testing.assert_allclose(
          np.asarray(b, np.float32),
          np.asarray(a, np.float32),
          rtol=1e-1,
          atol=2e-2,
      )

    # Extreme gradient scales (1e-25 and 1e+15) with sum reduction must stay
    # finite and accurate thanks to per-row dynamic rescaling in bf16 backward
    # GEMMs (no bf16 underflow/overflow).
    def ref_sum(hh, ww, wt):
      loss, _ = _ref_linear_ce(hh, ww, targets, wt, reduction="sum")
      return loss

    def fused_sum(hh, ww, wt):
      loss, _ = fused_linear_cross_entropy(
          hh, ww, targets, wt, chunk_size=16, reduction="sum"
      )
      return loss

    for scale in (1e-25, 1e15):
      scaled_wt = weights * jnp.asarray(scale, jnp.float32)
      gh_s, gw_s = jax.jit(jax.grad(fused_sum, argnums=(0, 1)))(h, w, scaled_wt)
      gh_r, gw_r = jax.grad(ref_sum, argnums=(0, 1))(h, w, scaled_wt)
      self.assertTrue(bool(jnp.all(jnp.isfinite(gh_s))))
      self.assertTrue(bool(jnp.all(jnp.isfinite(gw_s))))
      np.testing.assert_allclose(
          np.asarray(gh_s, np.float32) / scale,
          np.asarray(gh_r, np.float32) / scale,
          rtol=5e-2,
          atol=5e-2,
      )
      np.testing.assert_allclose(
          np.asarray(gw_s, np.float32) / scale,
          np.asarray(gw_r, np.float32) / scale,
          rtol=5e-2,
          atol=5e-2,
      )

  def test_vmap_and_nested_vmap_shared_and_batched_weights(self):
    h, w, targets, weights = self._make_inputs(
        shape_h=(3, 12, 16), v_dim=31, dtype=jnp.float32, seed=7
    )
    w_batched = jnp.stack([w, w * 0.8, w * 1.2], axis=0)

    def fused_loss(hh, ww, tt, wt):
      loss, _ = fused_linear_cross_entropy(
          hh, ww, tt, wt, chunk_size=5, reduction="mean"
      )
      return loss

    def ref_loss(hh, ww, tt, wt):
      loss, _ = _ref_linear_ce(hh, ww, tt, wt, reduction="mean")
      return loss

    # 1. vmap with shared weight (in_axes=(0, None, 0, 0)): forward, vmap(grad),
    #    and grad(sum(vmap(grad))).
    v_ref = jax.vmap(ref_loss, in_axes=(0, None, 0, 0))(h, w, targets, weights)
    v_fus = jax.jit(jax.vmap(fused_loss, in_axes=(0, None, 0, 0)))(
        h, w, targets, weights
    )
    np.testing.assert_allclose(
        np.asarray(v_fus), np.asarray(v_ref), rtol=1e-5, atol=1e-5
    )

    vg_ref = jax.vmap(
        jax.grad(ref_loss, argnums=(0, 1)), in_axes=(0, None, 0, 0)
    )(h, w, targets, weights)
    vg_fus = jax.jit(
        jax.vmap(jax.grad(fused_loss, argnums=(0, 1)), in_axes=(0, None, 0, 0))
    )(h, w, targets, weights)
    for a, b in zip(vg_ref, vg_fus):
      self.assertEqual(a.shape, b.shape)
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

    # 2. vmap with per-batch weight (in_axes=(0, 0, 0, 0)): grad + 2nd-order HVP.
    vb_ref = jax.vmap(jax.grad(ref_loss, argnums=(0, 1)))(
        h, w_batched, targets, weights
    )
    vb_fus = jax.jit(jax.vmap(jax.grad(fused_loss, argnums=(0, 1))))(
        h, w_batched, targets, weights
    )
    for a, b in zip(vb_ref, vb_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

    rng = np.random.default_rng(8)
    th = jnp.asarray(rng.standard_normal(h.shape) * 0.2, jnp.float32)
    tw = jnp.asarray(rng.standard_normal(w_batched.shape) * 0.2, jnp.float32)
    _, vhvp_ref = jax.jit(
        lambda: jax.jvp(
            lambda hh, ww: jax.vmap(jax.grad(ref_loss, argnums=(0, 1)))(
                hh, ww, targets, weights
            ),
            (h, w_batched),
            (th, tw),
        )
    )()
    _, vhvp_fus = jax.jit(
        lambda: jax.jvp(
            lambda hh, ww: jax.vmap(jax.grad(fused_loss, argnums=(0, 1)))(
                hh, ww, targets, weights
            ),
            (h, w_batched),
            (th, tw),
        )
    )()
    for a, b in zip(vhvp_ref, vhvp_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

    # 3. Nested vmap(vmap(...)) with shared and per-batch weights.
    h2 = jnp.stack([h, h * 0.7], axis=0)
    t2 = jnp.stack([targets, targets], axis=0)
    wt2 = jnp.stack([weights, weights * 0.5], axis=0)
    w2 = jnp.stack([w_batched, w_batched * 0.9], axis=0)

    nv_ref = jax.vmap(
        jax.vmap(jax.grad(ref_loss, argnums=0), in_axes=(0, None, 0, 0)),
        in_axes=(0, None, 0, 0),
    )(h2, w, t2, wt2)
    nv_fus = jax.jit(
        jax.vmap(
            jax.vmap(jax.grad(fused_loss, argnums=0), in_axes=(0, None, 0, 0)),
            in_axes=(0, None, 0, 0),
        )
    )(h2, w, t2, wt2)
    self.assertLess(float(jnp.max(jnp.abs(nv_ref - nv_fus))), 1e-4)

    nvb_ref = jax.vmap(jax.vmap(jax.grad(ref_loss, argnums=(0, 1))))(
        h2, w2, t2, wt2
    )
    nvb_fus = jax.jit(jax.vmap(jax.vmap(jax.grad(fused_loss, argnums=(0, 1)))))(
        h2, w2, t2, wt2
    )
    for a, b in zip(nvb_ref, nvb_fus):
      self.assertLess(float(jnp.max(jnp.abs(a - b))), 1e-4)

  def test_hlo_avoids_full_nv_materialization_and_uses_bf16_dots(self):
    n_tok, d_dim, v_dim, chunk = 1024, 128, 4096, 128
    h = jax.ShapeDtypeStruct((n_tok, d_dim), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((d_dim, v_dim), jnp.bfloat16)
    targets = jax.ShapeDtypeStruct((n_tok,), jnp.int32)
    weights = jax.ShapeDtypeStruct((n_tok,), jnp.float32)

    def fwd(hh, ww, tt, wt):
      return fused_linear_cross_entropy(
          hh, ww, tt, wt, chunk_size=chunk, reduction="mean"
      )

    def grad_fn(hh, ww, tt, wt):
      return jax.grad(lambda x, y: fwd(x, y, tt, wt)[0], argnums=(0, 1))(hh, ww)

    def meta_fn(hh, ww, tt, wt):
      def inner(x, y):
        gx, gy = grad_fn(x, y, tt, wt)
        return fwd(x - 0.01 * gx, y - 0.01 * gy, tt, wt)[0]

      return jax.grad(inner, argnums=(0, 1))(hh, ww)

    for label, fn in (("fwd", fwd), ("bwd1", grad_fn), ("bwd2", meta_fn)):
      hlo = jax.jit(fn).lower(h, w, targets, weights).as_text("hlo")
      # Must NEVER materialize a full [1024, 4096] logits or probs buffer!
      self.assertNotIn("1024,4096", hlo, msg=f"{label} materialized [N, V]!")
      # Must chunk into [128, 4096] tiles inside a while loop.
      self.assertIn("128,4096", hlo, msg=f"{label} missing chunked tile!")
      self.assertIn("while(", hlo, msg=f"{label} missing scan while loop!")
      # Must keep BF16 inputs directly into EVERY dot() (zero f32-input dots).
      val_dtypes = {}
      dot_count = 0
      for line in hlo.splitlines():
        m = re.match(r"\s*(?:ROOT\s+)?(\S+)\s*=\s*([a-z0-9]+)\[", line)
        if m:
          val_dtypes[m.group(1)] = m.group(2)
        dm = re.search(r"\bdot\(([^,]+),\s*([^,)]+)", line)
        if dm:
          dot_count += 1
          lhs_name, rhs_name = dm.group(1).strip(), dm.group(2).strip()
          self.assertEqual(
              val_dtypes.get(lhs_name),
              "bf16",
              msg=f"{label} dot lhs {lhs_name} is not bf16: {line}",
          )
          self.assertEqual(
              val_dtypes.get(rhs_name),
              "bf16",
              msg=f"{label} dot rhs {rhs_name} is not bf16: {line}",
          )
      self.assertGreater(dot_count, 0, msg=f"{label} had no dot ops!")
      # Specifically verify weight bf16[128,4096] is passed into the while loop
      # as bf16 (never widened to f32[128,4096] outside or inside the loop).
      self.assertIn("bf16[128,4096]{1,0}", hlo)
      self.assertNotIn(
          "f32[128,4096]{1,0} convert(ww",
          hlo,
          msg=f"{label} widened bf16 weight to f32!",
      )

  def test_empty_tokens_and_zero_weights_edge_cases(self):
    h = jnp.zeros((0, 16), jnp.float32)
    w = jnp.ones((16, 32), jnp.float32)
    targets = jnp.zeros((0,), jnp.int32)
    loss, lse = fused_linear_cross_entropy(h, w, targets, reduction="mean")
    self.assertEqual(loss.shape, ())
    self.assertEqual(lse.shape, (0,))
    self.assertEqual(float(loss), 0.0)

    h2, w2, t2, _ = self._make_inputs(shape_h=(8, 16), v_dim=32)
    zero_wt = jnp.zeros((8,), jnp.float32)
    loss0, _ = fused_linear_cross_entropy(
        h2, w2, t2, zero_wt, reduction="mean"
    )
    self.assertEqual(float(loss0), 0.0)
    gh0, gw0 = jax.grad(
        lambda hh, ww: fused_linear_cross_entropy(
            hh, ww, t2, zero_wt, reduction="mean", return_lse=False
        ),
        argnums=(0, 1),
    )(h2, w2)
    self.assertTrue(bool(jnp.all(gh0 == 0.0)))
    self.assertTrue(bool(jnp.all(gw0 == 0.0)))

  def test_primitive_exposed(self):
    self.assertEqual(
        fused_linear_cross_entropy_p.name, "fused_linear_cross_entropy"
    )


if __name__ == "__main__":
  unittest.main()

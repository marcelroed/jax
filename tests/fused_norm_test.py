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
from jax.experimental.fused_norm import (
    residual_rms_norm,
    residual_rms_norm_p,
    rms_norm,
    rms_norm_gated,
    rms_norm_gated_p,
    rms_norm_p,
)
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np


def _ref_rms_norm(x, weight=None, eps=1e-6):
  acc = jnp.promote_types(x.dtype, jnp.float32)
  xf = x.astype(acc)
  rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
  yf = xf * rstd
  if weight is not None:
    yf = yf * weight.astype(acc)
  return yf.astype(x.dtype)


def _ref_residual_rms_norm(x, residual, weight=None, eps=1e-6):
  acc = jnp.promote_types(x.dtype, jnp.float32)
  x_new = (x.astype(acc) + residual.astype(acc)).astype(x.dtype)
  return x_new, _ref_rms_norm(x_new, weight, eps)


def _ref_rms_norm_gated(x, gate, weight=None, eps=1e-6, gate_fn="sigmoid"):
  acc = jnp.promote_types(x.dtype, jnp.float32)
  g = gate.reshape(x.shape).astype(acc)
  act = jnn.sigmoid(g) if gate_fn == "sigmoid" else jnn.silu(g)
  normed = _ref_rms_norm(x, weight, eps).astype(acc)
  # Match fused computation before final cast to x.dtype:
  xf = x.astype(acc)
  rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
  nf = xf * rstd * (weight.astype(acc) if weight is not None else 1.0)
  del normed
  return (nf * act).astype(x.dtype)


class FusedNormTest(unittest.TestCase):

  def _rng(self, seed=0):
    return np.random.default_rng(seed)

  def test_rms_norm_fwd_1st_2nd_order_ad_and_vmap(self):
    rng = self._rng(10)
    for use_weight in (True, False):
      with self.subTest(use_weight=use_weight):
        x = jnp.asarray(rng.standard_normal((2, 5, 16)), jnp.float32)
        w = (
            jnp.asarray(rng.standard_normal((16,)), jnp.float32) + 1.0
            if use_weight
            else None
        )
        tx = jnp.asarray(rng.standard_normal((2, 5, 16)), jnp.float32)
        tw = (
            jnp.asarray(rng.standard_normal((16,)), jnp.float32)
            if use_weight
            else None
        )
        ct = jnp.asarray(rng.standard_normal((2, 5, 16)), jnp.float32)

        def scalar_prim(a, b):
          y = rms_norm(a, b, eps=1e-5)
          return jnp.sum(jnp.sin(y) + 0.3 * y * ct)

        def scalar_ref(a, b):
          y = _ref_rms_norm(a, b, eps=1e-5)
          return jnp.sum(jnp.sin(y) + 0.3 * y * ct)

        # Forward parity.
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda a, b: rms_norm(a, b, 1e-5))(x, w)),
            np.asarray(_ref_rms_norm(x, w, 1e-5)),
            rtol=1e-5,
            atol=1e-5,
        )

        # 1st-order JVP and grad.
        if use_weight:
          p_p, d_p = jax.jit(lambda: jax.jvp(scalar_prim, (x, w), (tx, tw)))()
          p_r, d_r = jax.jvp(scalar_ref, (x, w), (tx, tw))
          np.testing.assert_allclose(np.asarray(p_p), np.asarray(p_r), rtol=1e-5, atol=1e-5)
          np.testing.assert_allclose(np.asarray(d_p), np.asarray(d_r), rtol=1e-4, atol=1e-4)

          g_p = jax.jit(jax.grad(scalar_prim, (0, 1)))(x, w)
          g_r = jax.grad(scalar_ref, (0, 1))(x, w)
          for a, b in zip(g_p, g_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

          # 2nd-order HVP: jvp(grad).
          _, hvp_p = jax.jit(
              lambda: jax.jvp(jax.grad(scalar_prim, (0, 1)), (x, w), (tx, tw))
          )()
          _, hvp_r = jax.jvp(jax.grad(scalar_ref, (0, 1)), (x, w), (tx, tw))
          for a, b in zip(hvp_p, hvp_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

          # 2nd-order reverse-over-reverse: grad(grad) (TTT meta-grad pattern).
          def meta_loss(fn, a, b):
            ga, gb = jax.grad(fn, (0, 1))(a, b)
            return fn(a - 0.05 * ga, b - 0.05 * gb)

          mg_p = jax.jit(jax.grad(lambda a, b: meta_loss(scalar_prim, a, b), (0, 1)))(x, w)
          mg_r = jax.grad(lambda a, b: meta_loss(scalar_ref, a, b), (0, 1))(x, w)
          for a, b in zip(mg_p, mg_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

          # Reverse-over-forward: grad(jvp).
          def jvp_scalar(fn, a, b):
            return jax.jvp(fn, (a, b), (tx, tw))[1]

          gj_p = jax.jit(jax.grad(lambda a, b: jvp_scalar(scalar_prim, a, b), (0, 1)))(x, w)
          gj_r = jax.grad(lambda a, b: jvp_scalar(scalar_ref, a, b), (0, 1))(x, w)
          for a, b in zip(gj_p, gj_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
        else:
          g_p = jax.jit(jax.grad(lambda a: scalar_prim(a, None)))(x)
          g_r = jax.grad(lambda a: scalar_ref(a, None))(x)
          np.testing.assert_allclose(np.asarray(g_p), np.asarray(g_r), rtol=1e-4, atol=1e-4)
          _, hvp_p = jax.jit(
              lambda: jax.jvp(jax.grad(lambda a: scalar_prim(a, None)), (x,), (tx,))
          )()
          _, hvp_r = jax.jvp(jax.grad(lambda a: scalar_ref(a, None)), (x,), (tx,))
          np.testing.assert_allclose(np.asarray(hvp_p), np.asarray(hvp_r), rtol=1e-4, atol=1e-4)

    # Nested vmap with shared and per-example weights.
    xv = jnp.asarray(rng.standard_normal((2, 3, 4, 16)), jnp.float32)
    w_shared = jnp.asarray(rng.standard_normal((16,)), jnp.float32) + 1.0
    w_batched = jnp.asarray(rng.standard_normal((2, 3, 16)), jnp.float32) + 1.0
    for fn_p, fn_r, args in (
        (
            jax.vmap(jax.vmap(lambda a: rms_norm(a, w_shared, 1e-5))),
            jax.vmap(jax.vmap(lambda a: _ref_rms_norm(a, w_shared, 1e-5))),
            (xv,),
        ),
        (
            jax.vmap(jax.vmap(lambda a, b: rms_norm(a, b, 1e-5))),
            jax.vmap(jax.vmap(lambda a, b: _ref_rms_norm(a, b, 1e-5))),
            (xv, w_batched),
        ),
    ):
      np.testing.assert_allclose(
          np.asarray(jax.jit(fn_p)(*args)),
          np.asarray(fn_r(*args)),
          rtol=1e-5,
          atol=1e-5,
      )
      gp = jax.jit(jax.grad(lambda *a: jnp.sum(jnp.sin(fn_p(*a))), range(len(args))))(*args)
      gr = jax.grad(lambda *a: jnp.sum(jnp.sin(fn_r(*a))), range(len(args)))(*args)
      for a, b in zip(gp, gr):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

  def test_residual_rms_norm_fwd_1st_2nd_order_ad_and_vmap(self):
    rng = self._rng(20)
    x = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)
    res = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)
    w = jnp.asarray(rng.standard_normal((16,)), jnp.float32) + 1.0
    tx = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)
    tres = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)
    tw = jnp.asarray(rng.standard_normal((16,)), jnp.float32)
    c1 = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)
    c2 = jnp.asarray(rng.standard_normal((2, 6, 16)), jnp.float32)

    def scalar_prim(a, r, b):
      x_new, normed = residual_rms_norm(a, r, b, eps=1e-5)
      return jnp.sum(jnp.cos(x_new) * c1 + jnp.sin(normed) * c2)

    def scalar_ref(a, r, b):
      x_new, normed = _ref_residual_rms_norm(a, r, b, eps=1e-5)
      return jnp.sum(jnp.cos(x_new) * c1 + jnp.sin(normed) * c2)

    # Forward parity.
    xn_p, n_p = jax.jit(lambda a, r, b: residual_rms_norm(a, r, b, 1e-5))(x, res, w)
    xn_r, n_r = _ref_residual_rms_norm(x, res, w, 1e-5)
    np.testing.assert_allclose(np.asarray(xn_p), np.asarray(xn_r), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(n_p), np.asarray(n_r), rtol=1e-5, atol=1e-5)

    # 1st-order grad.
    g_p = jax.jit(jax.grad(scalar_prim, (0, 1, 2)))(x, res, w)
    g_r = jax.grad(scalar_ref, (0, 1, 2))(x, res, w)
    for a, b in zip(g_p, g_r):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

    # 2nd-order HVP: jvp(grad).
    _, hvp_p = jax.jit(
        lambda: jax.jvp(jax.grad(scalar_prim, (0, 1, 2)), (x, res, w), (tx, tres, tw))
    )()
    _, hvp_r = jax.jvp(jax.grad(scalar_ref, (0, 1, 2)), (x, res, w), (tx, tres, tw))
    for a, b in zip(hvp_p, hvp_r):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

    # 2nd-order reverse-over-reverse: grad(grad).
    def meta_loss(fn, a, r, b):
      ga, gr, gb = jax.grad(fn, (0, 1, 2))(a, r, b)
      return fn(a - 0.05 * ga, r - 0.05 * gr, b - 0.05 * gb)

    mg_p = jax.jit(jax.grad(lambda a, r, b: meta_loss(scalar_prim, a, r, b), (0, 1, 2)))(x, res, w)
    mg_r = jax.grad(lambda a, r, b: meta_loss(scalar_ref, a, r, b), (0, 1, 2))(x, res, w)
    for a, b in zip(mg_p, mg_r):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

    # vmap with batched weight.
    wb = jnp.stack([w, w * 0.5])
    vp = jax.jit(jax.vmap(residual_rms_norm, in_axes=(0, 0, 0)))(x, res, wb)
    vr = jax.vmap(_ref_residual_rms_norm, in_axes=(0, 0, 0))(x, res, wb)
    for a, b in zip(vp, vr):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)

  def test_rms_norm_gated_sigmoid_and_silu_1st_2nd_order_and_flat_gate(self):
    rng = self._rng(30)
    for gate_fn in ("sigmoid", "silu"):
      for flat_gate in (False, True):
        with self.subTest(gate_fn=gate_fn, flat_gate=flat_gate):
          x = jnp.asarray(rng.standard_normal((2, 4, 3, 8)), jnp.float32)
          gate_shape = (2, 4, 24) if flat_gate else (2, 4, 3, 8)
          gate = jnp.asarray(rng.standard_normal(gate_shape), jnp.float32)
          w = jnp.asarray(rng.standard_normal((8,)), jnp.float32) + 1.0
          tx = jnp.asarray(rng.standard_normal(x.shape), jnp.float32)
          tg = jnp.asarray(rng.standard_normal(gate.shape), jnp.float32)
          tw = jnp.asarray(rng.standard_normal(w.shape), jnp.float32)
          ct = jnp.asarray(rng.standard_normal(x.shape), jnp.float32)

          def scalar_prim(a, g, b):
            y = rms_norm_gated(a, g, b, eps=1e-5, gate_fn=gate_fn)
            return jnp.sum(jnp.sin(y) + 0.25 * y * ct)

          def scalar_ref(a, g, b):
            y = _ref_rms_norm_gated(a, g, b, eps=1e-5, gate_fn=gate_fn)
            return jnp.sum(jnp.sin(y) + 0.25 * y * ct)

          # Forward parity.
          np.testing.assert_allclose(
              np.asarray(jax.jit(lambda a, g, b: rms_norm_gated(a, g, b, 1e-5, gate_fn=gate_fn))(x, gate, w)),
              np.asarray(_ref_rms_norm_gated(x, gate, w, 1e-5, gate_fn=gate_fn)),
              rtol=1e-5,
              atol=1e-5,
          )

          # 1st-order grad.
          g_p = jax.jit(jax.grad(scalar_prim, (0, 1, 2)))(x, gate, w)
          g_r = jax.grad(scalar_ref, (0, 1, 2))(x, gate, w)
          for a, b in zip(g_p, g_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

          # 2nd-order HVP: jvp(grad).
          _, hvp_p = jax.jit(
              lambda: jax.jvp(jax.grad(scalar_prim, (0, 1, 2)), (x, gate, w), (tx, tg, tw))
          )()
          _, hvp_r = jax.jvp(jax.grad(scalar_ref, (0, 1, 2)), (x, gate, w), (tx, tg, tw))
          for a, b in zip(hvp_p, hvp_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

          # 2nd-order grad(grad).
          def meta_loss(fn, a, g, b):
            ga, gg, gb = jax.grad(fn, (0, 1, 2))(a, g, b)
            return fn(a - 0.05 * ga, g - 0.05 * gg, b - 0.05 * gb)

          mg_p = jax.jit(jax.grad(lambda a, g, b: meta_loss(scalar_prim, a, g, b), (0, 1, 2)))(x, gate, w)
          mg_r = jax.grad(lambda a, g, b: meta_loss(scalar_ref, a, g, b), (0, 1, 2))(x, gate, w)
          for a, b in zip(mg_p, mg_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)

  def test_bf16_mixed_precision_parity_and_compact_residuals(self):
    rng = self._rng(40)
    x = jnp.asarray(rng.standard_normal((2, 8, 32)), jnp.bfloat16)
    res = jnp.asarray(rng.standard_normal((2, 8, 32)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((32,)), jnp.float32) + 1.0
    ct = jnp.asarray(rng.standard_normal((2, 8, 32)), jnp.float32)

    # Forward + grad in BF16 with F32 weight (exact TTT / Transformer pattern).
    xn_p, n_p = jax.jit(lambda a, r, b: residual_rms_norm(a, r, b, 1e-6))(x, res, w)
    xn_r, n_r = _ref_residual_rms_norm(x, res, w, 1e-6)
    self.assertEqual(xn_p.dtype, jnp.bfloat16)
    self.assertEqual(n_p.dtype, jnp.bfloat16)
    np.testing.assert_allclose(np.asarray(xn_p, np.float32), np.asarray(xn_r, np.float32), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(n_p, np.float32), np.asarray(n_r, np.float32), rtol=2e-2, atol=2e-2)

    g_p = jax.jit(
        jax.grad(lambda a, r, b: jnp.sum(residual_rms_norm(a, r, b)[1].astype(jnp.float32) * ct), (0, 1, 2))
    )(x, res, w)
    g_r = jax.grad(
        lambda a, r, b: jnp.sum(_ref_residual_rms_norm(a, r, b)[1].astype(jnp.float32) * ct), (0, 1, 2)
    )(x, res, w)
    self.assertEqual(g_p[0].dtype, jnp.bfloat16)
    self.assertEqual(g_p[1].dtype, jnp.bfloat16)
    self.assertEqual(g_p[2].dtype, jnp.float32)
    for a, b in zip(g_p, g_r):
      np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=5e-2, atol=5e-2)

    # Verify residual_rms_norm VJP saves ONLY (x_new, w, rstd) — NOT separate x and residual!
    _, vjp_fn = jax.vjp(lambda a, r, b: residual_rms_norm(a, r, b), x, res, w)
    res_leaves = jax.tree.leaves(vjp_fn)
    full_shaped_res = [
        leaf for leaf in res_leaves
        if hasattr(leaf, "shape") and leaf.shape == x.shape
    ]
    self.assertEqual(
        len(full_shaped_res),
        1,
        msg=f"Expected only 1 full-shape residual (x_new), got {len(full_shaped_res)}: {[l.shape for l in res_leaves if hasattr(l, 'shape')]}",
    )

  def test_primitives_exposed(self):
    self.assertEqual(rms_norm_p.name, "rms_norm")
    self.assertEqual(residual_rms_norm_p.name, "residual_rms_norm")
    self.assertEqual(rms_norm_gated_p.name, "rms_norm_gated")


if __name__ == "__main__":
  unittest.main()

"""Run beside history.py, with python -B -m unittest test_history."""

import unittest
from unittest.mock import patch

import history as hx
import numpy as np


class HistoryChecks(unittest.TestCase):
    def setUp(self):
        self.rng = hx.stream(1800, 21)

    def test_calibration_agreement_and_gap(self):
        x, h = hx.idle_pairs(self.rng)
        q = h[:, 1:2] / h[:, :1]
        self.assertTrue(np.all(x[:, 2] == 0))
        a = hx.response(x, q, hx.SOURCE_LOSS)
        self.assertTrue(np.array_equal(a, hx.response(x, 1 - q, hx.TARGET_LOSS)))
        self.assertTrue(np.all((np.abs(q - 0.5) <= 0.075) | (np.abs(q - 0.5) >= 0.25)))
        x[:, 2] = 1
        dy = hx.response(x, q, hx.TARGET_LOSS) - hx.response(x, q, hx.SOURCE_LOSS)
        np.testing.assert_allclose(dy[:, 1], 0.30 * x[:, 1])
        np.testing.assert_allclose(dy[:, 0], 0.0)

    def test_intervention_and_redraw(self):
        n = 100
        x, q, h, redraw, order = hx.twins(self.rng, hx.RANGES["faster"], n)
        self.assertTrue(np.all(x[:, 0] >= 1.8) and np.all(x[:, 2] == 1))
        np.testing.assert_array_equal(x[:n], x[n:])
        np.testing.assert_allclose(q[:n] + q[n:], 1)
        self.assertTrue(np.all((0.1 <= abs(q - 0.5)) & (abs(q - 0.5) <= 0.225)))
        np.testing.assert_array_equal(np.sort(order), np.arange(n * 2))
        for a in (h, redraw):
            np.testing.assert_allclose(a[:, 1] / a[:, 0], q[:, 0])
            np.testing.assert_array_equal(a[:n, [0, 2, 3]], a[n:, [0, 2, 3]])
        self.assertTrue(np.all(h[:, [0, 2, 3]] != redraw[:, [0, 2, 3]]))

    def test_no_information_identity(self):
        x, q, *_ = hx.twins(self.rng, hx.RANGES["fresh"])
        y = hx.response(x, q, hx.TARGET_LOSS)
        floor = np.mean((x[:, 0] * (q[:, 0] - 0.5)) ** 2)
        for f in (0.5 * x[:, 0], x[:, 1] ** 2 - x[:, 0], np.cos(x[:, 0])):
            a = np.column_stack((f, y[:, 1]))
            stat = hx.score(y, a, a)
            self.assertAlmostEqual(stat["floor"], floor)
            self.assertAlmostEqual(
                stat["mse"], floor + np.mean((f - 0.5 * x[:, 0]) ** 2)
            )
            self.assertEqual(stat["gain"], 0.0)

    def test_backprop(self):
        params = hx.network(self.rng, (3, 5, 2))
        dx = self.rng.normal(size=(7, 3))
        grad = self.rng.normal(size=(7, 2))
        for linear in (True, False):
            layers = hx.forward(params, dx, linear)
            gin, grads = hx.backward(params, layers, grad, linear)
            for var, g in zip([dx] + params, [gin] + grads):
                t = self.rng.normal(size=var.shape)
                old = var.copy()
                var[:] = old + 1e-6 * t
                plus = hx.forward(params, dx, linear)[-1]
                var[:] = old - 1e-6 * t
                minus = hx.forward(params, dx, linear)[-1]
                var[:] = old
                self.assertAlmostEqual(
                    np.sum((plus - minus) * grad) / 2e-6, np.sum(t * g), places=7
                )

    def test_frozen_routing(self):

        with (
            patch.object(hx, "stream", wraps=hx.stream) as draws,
            patch.object(hx, "TRAIN_STEPS", 2),
            patch.object(hx, "DISTILL_STEPS", 2),
            patch.object(hx, "twins", side_effect=AssertionError),
        ):
            frozen = hx.fit(1801)
            self.assertEqual(
                sorted(c.args[1] for c in draws.call_args_list), list(range(1, 9))
            )
        x, q, h, _, order = hx.twins(self.rng, hx.RANGES["fresh"], 50)
        p = hx.predict(frozen, x, h, order)
        np.testing.assert_allclose(p["analytic"], hx.response(x, q, hx.TARGET_LOSS))
        np.testing.assert_allclose(p["swapped"], np.roll(p["bridge"], 50, axis=0))
        alt = hx.predict(frozen, x, h[order], order)
        np.testing.assert_allclose(p["permuted"], alt["bridge"])
        np.testing.assert_array_equal(p["mean_code"], alt["mean_code"])

        for weights in frozen[2]:
            weights[...] = 0
        b = hx.predict(frozen, x, h, order)
        self.assertFalse(np.allclose(b["teacher"], p["teacher"]))
        for name in set(p) - {"teacher"}:
            np.testing.assert_array_equal(p[name], b[name])


if __name__ == "__main__":
    unittest.main()

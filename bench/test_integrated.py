import unittest
import integrated as j
import numpy as np
import wires


class TestFollow(unittest.TestCase):
    def test_interval(self):
        rng = np.random.default_rng(577)
        for lam in [0, 0.1, 0.25, 0.99, 1]:
            for alpha in np.arange(0, 1.01, 0.1):
                d, l = rng.normal(size=(2, 27))
                weight = alpha + (1 - alpha) * lam
                y = weight * d + (1 - weight) * l
                noise = 0.01 * rng.normal(size=27)
                lo, hi = j.identify(d, l, y + noise, 0.025, lam)
                self.assertTrue(lo - 1.0e-10 <= alpha <= hi + 1.0e-10)
                lo, hi = j.identify(d, l, y, 1e-12, lam)
                self.assertAlmostEqual(lo, alpha if lam < 1 else 0)
                self.assertAlmostEqual(hi, weight)

    def test_edges(self):
        a = np.ones(4)
        self.assertEqual(j.identify(a, a, a, 0, 0), (0.0, 1.0))
        self.assertIsNone(j.identify(a, a, a * 1.5, 0.1, 0))
        self.assertIsNone(j.identify(2 * a, a, 3 * a, 0.1, 0))
        with self.assertRaises(ValueError):
            j.identify(a, a, a, -1.0, 1)

    def test_projection(self):
        rng = np.random.default_rng(999)
        y = rng.normal(size=(2, 2, 50, 2))
        p = j.additive(y)
        delta = y[0, 0] - y[1, 0] - y[0, 1] + y[1, 1]
        self.assertAlmostEqual(np.mean((y - p) ** 2), np.mean(delta**2) / 16)
        np.testing.assert_allclose(j.additive(p), p, atol=1.0e-12)
        self.assertAlmostEqual(np.mean((y - p) * p), 0.0)

    def test_numerical_guard(self):
        a = np.ones(3) * 1e155
        out = wires.diagnose(
            np.zeros((8, 2, 3, 2)), a, a, np.ones((2, 3)), a, a * 2, isolated=True
        )
        self.assertEqual(out["verdict"], "abstain")


if __name__ == "__main__":
    unittest.main()

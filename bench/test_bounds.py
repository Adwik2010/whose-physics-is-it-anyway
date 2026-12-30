"""Deterministic hand-built examples only. No simulation blocks."""

import unittest

import numpy as np

import wires
from bounds import audit_bounds, gain_bounds


def bound(g, cap=0.25, error=0):
    return gain_bounds(g, leak_cap=cap, error=error, assume_model=True)


class Bounds(unittest.TestCase):
    def test_exact_ambiguity_and_tipping_point(self):
        g = [0.25, 0.75, 0]
        r = bound(g)
        self.assertEqual((r["lower"], r["upper"], r["verdict"]), (0, 0.25, "abstain"))
        self.assertEqual(bound(g, 0.249)["verdict"], "yes")
        self.assertEqual(bound(g, 0.249)["margin_verdict"], "abstain")
        self.assertEqual(bound(g, 0.125)["margin_verdict"], "yes")
        self.assertEqual(bound([0.02, 0.98, 0], 0)["verdict"], "yes")
        self.assertEqual(bound([0.02, 0.98, 0], 0)["margin_verdict"], "no")
        self.assertEqual(bound([0, 0.25, 0.75])["verdict"], "no")

    def test_complete_and_zero_leakage(self):
        self.assertEqual(bound([1, 0, 0], 1)["lower"], 0)
        self.assertEqual(bound([1, 0, 0], 0.999)["lower"], 1)
        self.assertEqual(bound([0.25, 0.75, 0], 0)["lower"], 0.25)
        self.assertEqual(bound([0, 0, 1], 1)["verdict"], "no")

    def test_score_uncertainty_and_simplex(self):
        r = bound([0.25, 0.75, 0], 0.2, 0.01)
        self.assertEqual((r["lower"], r["upper"]), (0.05, 0.26))
        r = bound([0.5, 0.3, 0.08], 0.2, [0.3, 0.1, 0.02])
        self.assertEqual((r["d_min"], r["l_max"]), (0.5, 0.4))
        self.assertEqual((r["lower"], r["upper"]), (0.4, 0.74))

        for a, b, c, leak in [(0.4, 0.5, 0.1, 0.2), (0.74, 0.2, 0.06, 0)]:
            gains = np.array([a + b * leak, (1 - leak) * b, c])
            self.assertTrue(
                np.all(
                    abs(gains - [0.5, 0.3, 0.08]) <= np.array([0.3, 0.1, 0.02]) + 1e-15
                )
            )

    def test_contexts_and_incompatible_boxes(self):
        g = np.tile([[0.25], [0.75], [0]], (1, 4))
        g[0, :2] = [0.24, 0.26]
        self.assertEqual(bound(g, 0, 0.01)["lower"], 0.25)
        self.assertEqual(bound(g, 0, 0.009)["reason"], "incompatible")
        for bad in [[0.1, 0.9, 0.1], [0.2, 0.3, 0], [-0.1, 0.5, 0.6]]:
            self.assertEqual(bound(bad)["reason"], "incompatible")

    def test_undeclared_and_invalid(self):
        g = [1, 0, 0]
        self.assertEqual(gain_bounds(g, leak_cap=0.2, error=0)["reason"], "unverified")
        for r in [
            bound(g, -1),
            bound(g, 1.1),
            bound(g, 0.5, -0.1),
            bound(g, np.nan),
            bound([np.inf, 0, 0]),
        ]:
            self.assertEqual(r["verdict"], "abstain")
            self.assertNotIn("lower", r)
        with self.assertRaises(ValueError):
            bound([1, 0])

    def setUp(self):
        self.args = (
            np.ones(2),
            np.array([3.0, -3.0]),
            np.array([[0.125, 0.125], [0.375, 0.375]]),
            np.array([1.0, 2.0]),
            np.array([2.0, 1.0]),
        )

    def audit(self, y, cap=0.25):
        return audit_bounds(y, *self.args, leak_cap=cap, error=0, assume_model=True)

    def test_full_arrays(self):
        y = wires.factorial("code", *self.args, leak=0.25)
        np.testing.assert_array_equal(y, wires.factorial("mix", *self.args))
        self.assertEqual(self.audit(y)["verdict"], "abstain")
        self.assertEqual(
            self.audit(wires.factorial("mix", *self.args, leak=0.25))["lower"], 0.25
        )
        for leak in [0, 0.25]:
            maj = wires.factorial("majority", *self.args, leak=leak)
            self.assertEqual(self.audit(maj)["reason"], "incompatible")
        bad = wires.factorial("donor", *self.args, damage=True)
        self.assertEqual(self.audit(bad)["reason"], "specificity")
        y[0, 0, 0, 0] = np.nan
        self.assertEqual(self.audit(y)["reason"], "incomplete")
        args = (*self.args[:-1], self.args[-2])
        self.assertEqual(
            audit_bounds(
                np.zeros((8, 2, 2, 2)), *args, leak_cap=0.1, error=0, assume_model=True
            )["reason"],
            "no_gap",
        )

    def test_counterexamples_when_model_is_false(self):

        self.assertEqual(bound([0.25, 0, 0.75])["lower"], 0.25)

        u, t, mu, j, k = self.args
        outputs = []
        for m in range(8):
            d, l = (k if m & 1 else j), (k if m & 2 else j)
            actual = l + (d - l) / 8
            impulse = np.interp(
                actual, [1.0, 1.125, 1.875, 2.0], [1.0, 1.25, 1.75, 2.0]
            )
            outputs.append(wires.collide(np.broadcast_to(impulse, mu.shape), u, t, mu))
        np.testing.assert_array_equal(outputs, wires.factorial("mix", *self.args))
        self.assertEqual(self.audit(outputs, 0.125)["verdict"], "yes")


if __name__ == "__main__":
    unittest.main()

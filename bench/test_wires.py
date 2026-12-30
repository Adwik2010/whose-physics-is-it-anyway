"""Run beside wires.py with python -B -m unittest test_wires."""

import unittest

import wires as w
import numpy as np


class Audit(unittest.TestCase):
    def setUp(self):
        self.a = w.experiment(3800)
        self.args = tuple(self.a[k] for k in ("u", "t", "mu", "s", "j1"))

    def test_matching(self):

        ref = w.observations(self.a, "code")
        scores = w.ordinary(ref)
        self.assertEqual(scores["probe"]["score"], 1.0)
        self.assertLess(scores["probe_uc"]["score"], 1.0)
        self.assertGreater(scores["probe_uc"]["score"], 0.95)
        for graph in reversed(w.TRUTH):
            obs = w.observations(self.a, graph)
            self.assertEqual(set(obs), set(ref))
            for key in obs:
                self.assertIsInstance(obs[key], np.ndarray)
                np.testing.assert_array_equal(obs[key], ref[key])
            self.assertEqual(w.ordinary(obs), scores)
        np.testing.assert_array_equal(ref["output"], ref["target"])
        np.testing.assert_array_equal(ref["stitched"], ref["target"])

    def test_matched_history(self):
        u, t, mu, j, k = self.args
        for x in (u, t, mu[0], mu[1]):
            np.testing.assert_array_equal(x, w.partner(x))
        np.testing.assert_array_equal(w.partner(j), k)
        self.assertTrue(np.all(j[::2] < k[::2]))
        self.assertTrue(np.all(j[1::2] > k[1::2]))
        np.testing.assert_array_equal(self.a["changed"], w.partner(self.a["c"]))

    def test_independent_collision_and_truth(self):
        u, t, mu, j, k = self.args

        alpha = dict(mix=0.25, weak=0.02, borderline=0.08)
        for graph, truth in w.TRUTH.items():
            y = w.factorial(graph, *self.args)
            for mask in range(8):
                d, l, s = [(mask >> b) & 1 for b in (0, 1, 2)]
                if graph in alpha:
                    f = alpha[graph] * d + (1 - alpha[graph]) * l
                else:
                    f = dict(donor=d, code=l, shadow=s, majority=int(d + l + s >= 2))[
                        graph
                    ]
                impulse = (1 - f) * j + f * k
                np.testing.assert_allclose(
                    y[mask, :, :, 0], np.tile(impulse - u, (2, 1)), atol=1e-14
                )
                tangent = t - np.clip(t, -mu * impulse, mu * impulse)
                np.testing.assert_allclose(y[mask, :, :, 1], tangent, atol=1e-14)
            contrasts = np.max(abs(y[1::2] - y[::2]), axis=(1, 2, 3))
            self.assertEqual(
                truth, (int(contrasts[0] > 1e-10), int(max(contrasts) > 1e-10))
            )

    def test_signed_edits(self):
        u, t, mu, j, k = self.args
        y = w.factorial("donor", *self.args)

        y[1] = w.collide(np.tile(2 * j - k, (2, 1)), u, t, mu)
        r = w.diagnose(y, *self.args, isolated=True)
        self.assertAlmostEqual(r["score"], -1.0)
        self.assertEqual((r["verdict"], r["reason"]), ("abstain", "reversed"))
        y = w.factorial("code", *self.args)
        y[[1, 2]] = y[[2, 1]]
        self.assertEqual(w.diagnose(y, *self.args)["reason"], "unverified")
        self.assertEqual(w.diagnose(y, *self.args, isolated=True)["verdict"], "yes")

    def test_isolation_counterexample(self):
        bad = w.factorial("code", *self.args, leak=0.25)
        mixed = w.factorial("mix", *self.args)
        np.testing.assert_array_equal(bad, mixed)
        self.assertEqual(w.diagnose(bad, *self.args)["verdict"], "abstain")
        self.assertEqual(w.diagnose(bad, *self.args, isolated=True)["verdict"], "yes")
        singleton = w.diagnose(
            w.factorial("code", *self.args), *self.args, isolated=True
        )
        self.assertEqual(
            (singleton["donor"], singleton["local"], singleton["shadow"]), (0, 1, 0)
        )

    def test_friction_and_invalid_inputs(self):
        y = w.factorial("donor", *self.args)
        y[1, 1, :, 1] = y[1, 0, :, 1]
        self.assertEqual(
            w.diagnose(y, *self.args, isolated=True)["reason"], "specificity"
        )
        y[0, 1, 0, 0] = np.nan
        self.assertEqual(
            w.diagnose(y, *self.args, isolated=True)["reason"], "incomplete"
        )
        with self.assertRaises(ValueError):
            w.diagnose(y[:4], *self.args, isolated=True)
        u, t, mu, j, k = self.args
        a = u, t * 0, mu, j, k
        self.assertEqual(
            w.diagnose(w.factorial("donor", *a), *a, isolated=True)["reason"],
            "specificity",
        )

    def test_table(self):
        rows = list(w.block(3801))
        self.assertEqual(len(rows), 14 * len(w.TRUTH))
        for r in rows:
            self.assertEqual(sum(r[k] for k in ("tp", "fp", "tn", "fn", "abstain")), 1)
        table = {(r["graph"], r["method"]): r for r in rows}
        for graph in w.TRUTH:
            for method in ("shuffle", "code_edit"):
                self.assertEqual(
                    table[graph, method]["score"], float(graph != "shadow")
                )
            for method in ("damage", "unverified", "zero"):
                self.assertEqual(table[graph, method]["abstain"], 1)
        for method in ("factorial", "noisy"):
            self.assertEqual(table["code", method]["tn"], 1)
            self.assertEqual(table["majority", method]["tn"], 1)
            self.assertEqual(table["mix", method]["tp"], 1)
            self.assertEqual(table["weak", method]["fn"], 1)
            self.assertEqual(table["borderline", method]["abstain"], 1)
        self.assertEqual(table["majority", "factorial_any"]["tp"], 1)
        self.assertEqual(table["code", "leak"]["fp"], 1)


if __name__ == "__main__":
    unittest.main()

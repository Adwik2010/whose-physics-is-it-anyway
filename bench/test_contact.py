import unittest
from contact import *


class Contact(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(12)
        self.s = states(self.r, 37, "joint")
        self.c = states(self.r, 112, "common")

    def test_gradient(self):
        x, z = encode(self.s)
        y = truth(self.s, 0, 0)
        for k in (0, 1, 16):
            p = [v.astype(float) for v in init(self.r, k)]
            g = grad(p, k, x, z, y)
            loss = lambda: np.sum((run(p, k, x, z) - y) ** 2) / (2 * len(x))
            for i, m in enumerate(p):
                d = self.r.normal(size=m.shape)
                m += 1e-6 * d
                plus = loss()
                m -= 2e-6 * d
                minus = loss()
                m += 1e-6 * d
                self.assertAlmostEqual(
                    (plus - minus) / 2e-6, np.sum(g[i] * d), places=7
                )

    def test_ports(self):
        np.testing.assert_array_equal(truth(self.c, 0, 0), truth(self.c, 1, 1))
        u, t, m, w, a = self.s
        x, z = encode(self.s)
        xx, zz = encode((u, t, m * 2, w * 2, a))
        for x1, x2 in ((x, xx), (z, zz)):
            np.testing.assert_array_equal(swap(x1, True), x2)
            mat = self.r.normal(size=(x1.shape[1], 12))
            np.testing.assert_allclose(x2 @ mat, x1 @ swap(mat.T, True).T)
        y = truth(self.s, 0, 1)
        self.assertGreater(rms(y[:, 1] - truth(self.s, 1, 1)[:, 1]), 0.03)

    def test_readout_and_lock(self):
        for k in (1, 16, 0):
            a, b = [[t.astype(float) for t in init(self.r, k)] for _ in range(2)]
            maps = {"ridge": bridge(a, b, k, self.c)}
            lift = fitlift(b, k, self.c)
            p, q = [predict(a, b, k, maps, lift, self.s, j, True) for j in [0, 1]]
            for name in ("receiver", "lock", "lockshift"):
                np.testing.assert_array_equal(p[name], q[name])
            for name in ("shift", "lift", "nativefix", "cov", "clamp", "interp"):
                np.testing.assert_allclose(p[name][:, 0], p["donor"][:, 0], atol=1e-9)
            if k == 1:
                np.testing.assert_allclose(p["lift"], p["cov"], atol=1e-9)

    def test_coordinate_covariance(self):
        k = 16
        b = [t.astype(float) for t in init(self.r, k)]
        x, z = encode(self.s)
        normal = truth(self.s, 0, 0)[:, :1]
        M = np.eye(k) + 0.06 * self.r.normal(size=(k, k))
        off = self.r.normal(size=k)
        c = [v.copy() for v in b]
        c[2] = b[2] @ M
        c[3] = b[3] @ M + off
        c[4] = np.linalg.solve(M, b[4])
        c[5] = b[5] - off @ c[4]
        c[6][:k] = np.linalg.solve(M, b[6][:k])
        c[7] = b[7] - off @ c[6][:k]

        def edit(p):
            h = prefix(p, k, x, z)[-1]
            B, v = fitlift(p, k, self.c)
            shift = (basis(x, normal) - basis(x, h @ p[4] + p[5])) @ B[:, :-1]
            return suffix(p, k, correct(p, h + shift, normal, v), z)[-1]

        np.testing.assert_allclose(run(b, k, x, z), run(c, k, x, z), atol=1e-9)
        np.testing.assert_allclose(edit(b), edit(c), atol=1e-7)


if __name__ == "__main__":
    unittest.main()

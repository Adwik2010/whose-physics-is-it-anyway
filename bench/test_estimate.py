import csv
import random
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from estimate import estimate, predict


class EstimatorTests(unittest.TestCase):
    def check(self, moments, cap, tol, target, expected):
        point, interval = estimate(*moments, cap, tol)
        self.assertAlmostEqual(point, target, places=12)
        if expected is None:
            self.assertIsNone(interval)
        else:
            self.assertIsNotNone(interval)
            for value, goal in zip(interval, expected):
                self.assertAlmostEqual(value, goal, places=12)

    def test_cap_inversion(self):
        self.check((1, 0.5, 0.25), 0, 0.1, 0.5, (0.4, 0.6))
        self.check((1, 0.5, 0.25), 0.2, 0.1, 0.5, (0.25, 0.6))
        self.check((1, 0.5, 0.25), 0.4, 0.1, 0.5, (0, 0.6))
        self.check((1, 0.5, 0.25), 1, 0.1, 0.5, (0, 0.6))

    def test_flat(self):
        self.check((0, 0, 0.01), 0.2, 0.1, 0.5, (0, 1))
        self.check((0, 0, 0.02), 0.2, 0.1, 0.5, None)
        self.check((1e-25, 0, 0), 0.2, 0.1, 0, (0, 1))

    def test_clipping(self):
        self.check((1, -0.1, 0.01), 0, 0.2, 0, (0, 0.1))
        self.check((1, 1.1, 1.21), 0, 0.2, 1, (0.9, 1))
        self.check((1, -0.2, 0.04), 0, 0.1, 0, None)
        self.check((1, 1.2, 1.44), 0, 0.1, 1, None)

    def test_tangent_and_incompatible(self):
        self.check((1, 0.5, 0.26), 0.25, 0.1, 0.5, (1 / 3, 0.5))
        self.check((1, 1, 1.01), 0.25, 0.1, 1, (1, 1))
        self.check((1, 0, 0.01), 0.25, 0.1, 0, (0, 0))
        self.check((1, 0.5, 0.27), 0.25, 0.1, 0.5, None)

    def test_grid_against_direct_loss(self):
        rng = random.Random(19)
        for _ in range(300):
            xx = 10 ** rng.uniform(-4, 3)
            goal = rng.uniform(-0.5, 1.5)
            floor = rng.uniform(0, 0.2)
            cap, tol = rng.random(), rng.uniform(0, 0.3)
            _, interval = estimate(xx, xx * goal, xx * goal**2 + floor**2, cap, tol)
            for i in range(101):
                a = i / 100
                best = min(a + (1 - a) * cap, max(a, goal))
                fits = xx * (best - goal) ** 2 + floor**2 <= tol**2
                covered = interval is not None and interval[0] <= a <= interval[1]
                self.assertEqual(fits, covered)

    def test_csv_contract(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            data, cal, out = (
                Path(directory) / f"{s}.csv" for s in ("in", "cal", "out")
            )
            cal.write_text(
                "kind,value\nwrite,0.083\nwrite,0.29000000000000004\n"
                "decoder,0.08\ndecoder,0.098\n",
                encoding="utf-8",
            )
            data.write_text(
                "id,mode,xx,xr,rr\n001,natural,1,0.5,0.25\n"
                "B,write,1,0.5,0.25\nC,write,0,0,0.3\n"
                "D,write,1,0.39,0.1521\n",
                encoding="utf-8",
            )
            predict(data, cal, out)
            with out.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(
                    reader.fieldnames,
                    "id point feasible lo hi positive cap tol".split(),
                )
                a, b, c, d = reader
            self.assertEqual(a["id"], "001")
            self.assertEqual(float(a["cap"]), 0)
            self.assertAlmostEqual(float(a["tol"]), 0.1)
            self.assertEqual(float(b["cap"]), 0.29)
            self.assertEqual(b["positive"], "1")
            self.assertEqual(
                [c[s] for s in ("feasible", "lo", "hi", "positive")], ["0", "", "", "0"]
            )
            self.assertEqual(d["positive"], "0")
            cal.write_text("kind,value\nwrite,0.291\ndecoder,0.098\n", encoding="utf-8")
            predict(data, cal, out)
            with out.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(float(list(csv.DictReader(stream))[1]["cap"]), 0.30)


if __name__ == "__main__":
    unittest.main()

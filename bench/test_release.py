import unittest, csv
from pathlib import Path
import estimate, estimate_locked

ROOT = Path(__file__).parent


def read(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class Stability(unittest.TestCase):
    def test_exact_array_boundary(self):
        import integrated
        import tempfile

        self.assertIsNone(
            integrated.identify([1, 0], [0, 0], [0.5, 0.0282842712476], 0.02, 0.25)
        )
        self.assertIsNone(
            integrated.identify([1e-8, 0], [0, 0], [5e-9, 1e-8], 1e-9, 0.25)
        )
        self.assertIsNone(
            integrated.identify([1.0e-9, 0], [0, 0], [0.5e-9, 3.0e-11], 2.0e-11, 0.25)
        )
        self.assertEqual(
            integrated.identify([7 / 64, 7 / 64], [0, 0], [2 / 64, 4 / 64], 1 / 64, 0),
            (3 / 7, 3 / 7),
        )
        with tempfile.TemporaryDirectory() as d:
            i, c, o = (Path(d) / v for v in ["input.csv", "cal.csv", "out.csv"])
            i.write_text(
                "id,mode,xx,xr,rr\n1,write,1,.5,.25000400000000001\n2,write,1,.5,.250004\n"
            )
            c.write_text("kind,value\ndecoder,0\nwrite,.25\n")
            estimate.predict(i, c, o)
            with o.open() as f:
                a, b = list(csv.DictReader(f))
            self.assertEqual(a["feasible"], "0")
            self.assertEqual(b["feasible"], "1")
            self.assertEqual(float(b["hi"]), 0.5)

    def test_tangency(self):
        args = (49 / 4096, 21 / 4096, 10 / 4096, 0, 1 / 64)
        self.assertIsNone(estimate_locked.estimate(*args)[1])
        self.assertEqual(estimate.estimate(*args)[1], (3 / 7, 3 / 7))
        self.assertIsNone(estimate.estimate(*args[:-1], 0.015624999)[1])
        lo, hi = estimate.estimate(*args[:-1], 0.015625001)[1]
        self.assertLess(lo, 3 / 7)
        self.assertGreater(hi, 3 / 7)

    def test_all_decisions(self):
        n = 0
        for folder, q, p in [
            ("audit_data", "input", "predictions"),
            ("boundary_data", "probes", "locked"),
        ]:
            for r, z in zip(
                read(folder + "/" + q + ".csv"),
                read(folder + "/" + p + ".csv"),
                strict=True,
            ):
                self.assertEqual(r["id"], z["id"])
                pt, span = estimate.estimate(
                    float(r["xx"]),
                    float(r["xr"]),
                    float(r["rr"]),
                    float(z["cap"]),
                    float(z["tol"]),
                )
                self.assertAlmostEqual(pt, float(z["point"]), places=11)
                self.assertEqual(int(span is not None), int(z["feasible"]))
                self.assertEqual(
                    int(bool(span) and span[0] > 1e-10), int(z["positive"])
                )
                if span:
                    self.assertAlmostEqual(span[0], float(z["lo"]), places=10)
                    self.assertAlmostEqual(span[1], float(z["hi"]), places=10)
                n += 1
        self.assertEqual(n, 504)


if __name__ == "__main__":
    unittest.main()

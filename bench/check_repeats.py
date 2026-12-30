"""Check one repeated calibration run against the reference and its design invariants."""

from pathlib import Path
import argparse
import csv
import math
from reproduce import compare
from estimate import estimate


def check(root):
    ref = Path(__file__).resolve().parent / "repeats"

    def load(name, count):
        compare(ref / name, root / name)
        with (root / name).open(newline="") as h:
            records = list(csv.DictReader(h))
        assert len(records) == count
        return records

    calibration = load("checks.csv", 372)
    cases = load("cases.csv", 3744)
    for j in range(6):
        base = 8100 + 20 * j
        train = [r for r in calibration if int(r["split"]) == j]
        test = [r for r in cases if int(r["split"]) == j]
        assert len(train) == 62 and len(test) == 624
        assert {int(r["seed"]) for r in train} == set(range(base, base + 6))
        assert {int(r["seed"]) for r in test} == set(range(base + 10, base + 13))
        assert (
            len(
                {
                    tuple(r[k] for k in ("seed", "speed", "mode", "weight", "padding"))
                    for r in test
                }
            )
            == 624
        )
        cap = (
            math.ceil(
                100 * max(float(r["value"]) for r in train if r["kind"] == "write")
                - 1e-10
            )
            / 100
        )
        mx = max(float(r["value"]) for r in train if r["kind"] == "decoder")
        for r in test:
            limit = 0 if r["mode"] == "natural" else cap
            tol = mx + float(r["padding"])
            assert math.isclose(float(r["budget"]), tol, abs_tol=1e-12)
            assert float(r["cap"]) == limit
            point, span = estimate(
                *(float(r[k]) for k in ["xx", "xr", "rr"]), limit, tol
            )
            assert abs(point - float(r["point"])) < 1e-10
            assert int(span is not None) == int(r["feasible"])
            assert int(span is not None and span[0] > 1e-10) == int(r["positive"])
            if span:
                assert (
                    max(abs(v - float(r[k])) for k, v in zip(["lo", "hi"], span))
                    < 1e-10
                )
            if r["mode"] in ("natural", "clean", "constant"):
                a = float(r["weight"])
                valid = float(r["rms"]) <= tol and float(r["leak"]) <= limit
                contains = span is not None and span[0] - 1e-10 <= a <= span[1] + 1e-10
                assert int(valid) == int(r["valid"])
                assert int(contains) == int(r["contains"])
                assert not valid or contains
                assert int((a - limit) * math.sqrt(float(r["xx"])) > 2 * tol) == int(
                    r["guarantee"]
                )
            else:
                assert not int(r["valid"]) and r["guarantee"] == ""
    print("Checked six disjoint splits and all reported intervals.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    check(p.parse_args().directory)

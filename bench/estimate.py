"""Infer a weight interval from aggregate squared errors and independent calibration."""

import argparse
import csv
import math


def rows(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} requires columns {fields}")
        yield from reader


def number(raw):
    value = Decimal(raw)
    if not value.is_finite():
        raise ValueError(f"Nonfinite value {raw!r}")
    return value


def calibrate(path):
    maxima = {"write": None, "decoder": None}
    for row in rows(path, ("kind", "value")):
        kind, value = row["kind"], number(row["value"])
        if kind not in maxima or value < 0 or (kind == "write" and value > 1):
            raise ValueError(f"Invalid calibration row {row}")
        if maxima[kind] is None or value > maxima[kind]:
            maxima[kind] = value
    if None in maxima.values():
        raise ValueError("Calibration requires both write and decoder records")
    cap = Decimal(math.ceil(100 * maxima["write"] - Decimal("1e-10"))) / 100
    return cap, maxima["decoder"] + Decimal(".002")


from decimal import Decimal, localcontext
from fractions import Fraction


def estimate(xx, xr, rr, cap, tol):
    """Evaluate feasibility exactly on decimal spellings, then round the roots.

    The original locked predictor is in estimate_locked.py for archival replay.
    """
    if (
        not all(math.isfinite(z) for z in (xx, xr, rr, cap, tol))
        or not 0 <= cap <= 1
        or tol < 0
    ):
        raise ValueError("Invalid moments or limits")
    if xx < 0 or rr < 0 or (xx == 0 and xr != 0):
        raise ValueError("Inconsistent second moments")
    x, h, r, f, t = [Fraction(str(v)) for v in (xx, xr, rr, cap, tol)]
    c = r - t * t
    if not x:
        return 0.5, (0.0, 1.0) if c <= 0 else None
    point = max(Fraction(0), min(Fraction(1), h / x))
    if x * point**2 - 2 * h * point + c > 0:
        return float(point), None
    disc = h * h - x * c

    def dec(a):
        return Decimal(a.numerator) / Decimal(a.denominator)

    with localcontext() as ctx:
        ctx.prec = 70
        s = dec(disc).sqrt()
        v = dec(h) + (s if h >= 0 else -s)
        roots = sorted([v / dec(x), dec(c) / v]) if v else [Decimal(0), Decimal(0)]

        upper = Decimal(1) if x - 2 * h + c <= 0 else roots[1]
        lower = Decimal(0)
        if f < point and x * f * f - 2 * h * f + c > 0:
            lower = (roots[0] - dec(f)) / (1 - dec(f))
        return float(point), (float(max(0, lower)), float(min(1, upper)))


def predict(input_path, calibration_path, output_path):
    write_cap, tol = calibrate(calibration_path)
    caps = {"natural": 0.0, "write": write_cap}
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("id", "point", "feasible", "lo", "hi", "positive", "cap", "tol")
        )
        for row in rows(input_path, ("id", "mode", "xx", "xr", "rr")):
            cap = caps[row["mode"]]
            xx, xr, rr = (number(row[key]) for key in ("xx", "xr", "rr"))
            point, interval = estimate(xx, xr, rr, cap, tol)
            feasible = interval is not None
            lo, hi = interval if feasible else (None, None)
            positive = feasible and lo > 1e-10
            writer.writerow(
                (row["id"], point, int(feasible), lo, hi, int(positive), cap, tol)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("calibration_csv")
    parser.add_argument("predictions_csv")
    args = parser.parse_args()
    predict(args.input_csv, args.calibration_csv, args.predictions_csv)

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
    value = float(raw)
    if not math.isfinite(value):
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
    cap = math.ceil(100 * maxima["write"] - 1e-10) / 100
    return cap, maxima["decoder"] + 0.002


def estimate(xx, xr, rr, cap, tol):
    """Return the clipped least-squares b and either (a_low, a_high) or None."""
    if xx < 0 or rr < 0 or (xx == 0 and xr != 0):
        raise ValueError("Inconsistent second moments")
    if xx == 0:
        return 0.5, (0.0, 1.0) if math.sqrt(rr) <= tol else None

    point = min(1.0, max(0.0, xr / xx))

    c = 0.0 if math.sqrt(rr) == tol else rr - tol * tol
    q1 = math.fsum([xx, -xr, -xr, c])
    if c <= 0 and q1 <= 0:
        return point, (0.0, 1.0)
    if (point == 0.0 and c > 0) or (point == 1.0 and q1 > 0):
        return point, None
    scale = max(xx, abs(xr), abs(c))
    x, h, k = xx / scale, xr / scale, c / scale
    disc = h * h - x * k
    if disc < 0:
        return point, None
    if disc == 0:
        low = high = point
    else:
        v = h + math.copysign(math.sqrt(disc), h)
        low, high = sorted((v / x, k / v))

    b_lo = max(0.0, min(low, point))
    b_hi = min(1.0, max(high, point))

    a_lo = 0.0 if b_lo <= cap else (b_lo - cap) / (1.0 - cap)
    return point, (a_lo, b_hi)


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

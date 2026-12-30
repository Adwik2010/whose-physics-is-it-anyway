"""Follow-up. D and L are computed in separate learned heads. Only the selector is wired."""

import history as h
import contact as c
import numpy as np
import argparse, csv
from pathlib import Path


def additive(z):
    return (
        z.mean(0, keepdims=True)
        + z.mean(1, keepdims=True)
        - z.mean((0, 1), keepdims=True)
    )


def identify(d, l, y, tol, cap):
    """Public array API. Treat decimal representations as exact observations."""
    from estimate import estimate
    from fractions import Fraction

    d, l, y = (np.asarray(x, dtype=object) for x in [d, l, y])
    if d.shape != l.shape or y.shape != d.shape or d.size == 0:
        raise ValueError("matched nonempty arrays required")
    xx = xr = rr = Fraction(0)
    for a, b, c0 in zip(d.flat, l.flat, y.flat):
        da, lb, out = (Fraction(str(u)) for u in (a, b, c0))
        x, r = da - lb, out - lb
        xx += x * x
        xr += x * r
        rr += r * r
    return estimate(xx / d.size, xr / d.size, rr / d.size, cap, tol)[1]


def _recorded_interval(d, l, y, tol, cap):
    """Set of constant donor weights with RMS readout error <= tol and leak in [0,cap]."""
    d, l, y = [np.asarray(a, dtype=float) for a in (d, l, y)]
    if d.shape != l.shape or y.shape != d.shape or d.size == 0:
        raise ValueError("matched nonempty arrays required")
    if not (
        np.isfinite([d, l, y]).all() and 0 <= cap <= 1 and np.isfinite(tol) and tol >= 0
    ):
        raise ValueError("bad evidence or assumptions")
    a, b = d - l, y - l
    power = np.mean(a * a)
    if power == 0:
        return (0.0, 1.0) if c.rms(b) <= tol else None
    center = np.mean(a * b) / power
    budget = tol**2 - np.mean((b - center * a) ** 2)
    if budget < -1e-14:
        return None
    r = np.sqrt(max(0.0, budget) / power)
    lo, hi = max(0.0, center - r), min(1.0, center + r)
    if hi < lo - 1e-12:
        return None
    hi = max(0.0, hi)
    lo = min(hi, lo)
    return (0.0 if cap == 1 else max(0.0, (lo - cap) / (1 - cap)), hi)


def actor(net, fit, x, z, n):

    proxy = x.copy()
    proxy[:, -2:] = 0
    proxy[:, -3] = np.clip(c.basis(x, n[:, None]) @ fit[:, -1], -0.86, 0.88)
    return np.stack([c.run(net, 0, proxy, c.swap(z, j)) for j in [False, True]], axis=1)


def block(seed, n=512):
    results, ids = [], []
    parents = h.fit(seed)
    net = c.train(seed, 0, 1)
    bank = c.states(np.random.default_rng([seed, 610]), 2048, "common")
    fit = c.fitlift(net, 0, bank)[0]
    for i, (reg, limits) in enumerate([("joint", (0.4, 1.0)), ("fast", (1.0, 1.16))]):
        query, q, hist, _, order = h.twins(h.stream(seed, 88 + i), limits, n)
        pred = h.predict(parents, query, hist, order)
        d, l = pred["donor"][:, 0], pred["bridge"][:, 0]
        u, t, _ = query.T
        o = np.ones(len(u), dtype=int)
        x, z = c.encode((u, t, o, o, q[:, 0]))
        target = np.stack(
            [c.truth((u, t, 0 * o, k * o, q[:, 0]), 0, 1) for k in [1, 2]], axis=1
        )
        grid = lambda y: y.reshape(2, n, 2, 2).transpose(0, 2, 1, 3)
        target = grid(target)
        oracle = additive(target)
        for alpha in [0.0, 0.25, 1.0]:
            natural = actor(net, fit, x, z, alpha * d + (1 - alpha) * l)
            p = grid(natural)
            for method, yy in [
                ("actual", p),
                ("project", additive(p)),
                ("oracle", oracle),
            ]:
                met = c.assess(yy, target)
                gate = (
                    max(met["normal"], met["tangent"]) <= 0.03
                    and max(met["m_err"], met["f_err"]) <= 0.30
                )
                results.append(
                    dict(
                        seed=seed,
                        regime=reg,
                        alpha=alpha,
                        method=method,
                        gate=int(gate and met["interaction"] < 1.0 - 1e-10),
                        total=int(
                            met["tangent"] < c.rms((oracle - target)[..., 1]) - 1e-10
                        ),
                        **met,
                    )
                )
            for kind, leak in [("natural", 0.0), ("clean", 0.0), ("leaky", 0.25)]:
                dd = d if kind == "natural" else np.roll(d, n)
                b = alpha + (1 - alpha) * leak
                signal = b * dd + (1 - b) * l
                y = natural if kind == "natural" else actor(net, fit, x, z, signal)
                D, L = (
                    np.broadcast_arrays(dd[:, None], np.empty((1, 2)))[0],
                    np.broadcast_arrays(l[:, None], np.empty((1, 2)))[0],
                )
                for read, val in [
                    ("internal", signal[:, None] + np.zeros((1, 2))),
                    ("final", y[:, :, 0]),
                ]:
                    err = c.rms(val - signal[:, None])
                    for tol in [0.005, 0.01, 0.02, 0.04]:
                        for cap in [0.25, 0.0] if leak else [0.0]:
                            bounds = _recorded_interval(D, L, val, tol, cap)
                            row = dict(
                                seed=seed,
                                regime=reg,
                                alpha=alpha,
                                kind=kind,
                                cap=cap,
                                read=read,
                                tol=tol,
                                gap=c.rms(D - L),
                                err=err,
                                within=int(err <= tol),
                                feasible=int(bounds is not None),
                                lower="",
                                upper="",
                                includes=0,
                                positive=0,
                                ambiguous=0,
                            )
                            if bounds is not None:
                                lo, hi = bounds
                                row.update(
                                    lower=lo,
                                    upper=hi,
                                    includes=int(lo - 1.0e-10 <= alpha <= hi + 1.0e-10),
                                    positive=int(lo > 1.0e-10),
                                    ambiguous=int(lo <= 1.0e-10 < hi),
                                )
                            if err <= tol and cap >= leak:
                                assert row["includes"]
                            ids.append(row)
    return results, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    for i in range(a.n):
        for name, rows in zip(["response", "identification"], block(a.start + i)):
            with open(a.out / (name + ".csv"), "a", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                if not i:
                    w.writeheader()
                w.writerows(rows)
        print(a.start + i, flush=True)

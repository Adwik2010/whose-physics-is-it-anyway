"""Generate disjoint calibration and stress-test panels using independent decoders."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor

import integrated as g
from integrated import h, c, np, actor
from estimate import estimate
from challenge import save

MARGINS = (0.0, 0.002, 0.005, 0.01)
WEIGHTS = (0.0, 0.2, 0.3, 0.5, 1.0)


def receiver(seed):
    net = c.train(seed, 0, 1)
    bank = c.states(np.random.default_rng([seed, 610]), 2048, "common")
    return net, c.fitlift(net, 0, bank)[0]


def calibrate(base):
    r = np.random.default_rng([base, 7251])
    checks = []
    for i in range(32):
        local, d = r.uniform(0.1, 0.3), r.uniform(0.6, 0.8)
        w = r.uniform(0, 0.25)
        delivered = local + w * (d - local)
        checks.append(
            dict(
                kind="write",
                seed=base,
                trial=i,
                value=(delivered - local) / (d - local),
            )
        )
    cap = np.ceil(max(a["value"] for a in checks) * 100 - 1e-10) / 100
    for seed in range(base, base + 6):
        net, fit = receiver(seed)
        for i in range(5):
            u = np.tile(r.uniform(0.4, 1.0, 512), 2)
            t = np.tile(r.uniform(-1.0, 1.0, 512), 2)
            q = r.uniform(0.25, 0.75, len(u))
            o = np.ones(len(u), int)
            x, z = c.encode((u, t, o, o, q))
            signal = u * q
            y = actor(net, fit, x, z, signal)[:, :, 0]
            checks.append(
                dict(
                    kind="decoder", seed=seed, trial=i, value=c.rms(y - signal[:, None])
                )
            )
    return checks, cap, max(a["value"] for a in checks if a["kind"] == "decoder")


def dispatch(kind, d, l, u, a, leak, hetero):
    """Delivered candidates and selector, for explicit inspection at the write port."""
    dd = d if kind == "natural" else np.roll(d, len(d) // 2)
    if kind == "constant":
        local = l + leak * (dd - l)
    elif kind == "varying":
        local = l + hetero * (dd - l)
    elif kind == "increment":
        local = l + 0.25 * (dd - d)
    else:
        local = l.copy()
    weight = 1 / (1 + np.exp(-20 * (u - 0.7))) if kind == "gate" else a
    return dd, local, weight


def evaluate(seed, cap, maximum):
    params = h.fit(seed)
    net, fit = receiver(seed)
    for i, (reg, limits) in enumerate([("normal", (0.4, 1.0)), ("fast", (1.0, 1.16))]):
        query, q, hist, _, order = h.twins(h.stream(seed, 88 + i), limits, 512)
        preds = h.predict(params, query, hist, order)
        d, l = preds["donor"][:, 0], preds["bridge"][:, 0]
        u, t, _ = query.T
        o = np.ones(len(u), dtype=int)
        x, z = c.encode((u, t, o, o, q[:, 0]))
        rng = np.random.default_rng([seed, 3483, i])
        for a in WEIGHTS:
            leak = rng.uniform(0, 0.25)
            hetero = rng.uniform(0, 0.25, len(u))
            for mode in (
                "natural",
                "clean",
                "constant",
                "varying",
                "increment",
                "gate",
            ):
                if mode == "gate" and a != 0:
                    continue
                dd, local, weight = dispatch(mode, d, l, u, a, leak, hetero)
                if mode in ("clean", "gate", "natural"):
                    np.testing.assert_array_equal(local, l)
                if mode == "constant":
                    np.testing.assert_allclose(local, (1 - leak) * l + leak * dd)
                if mode == "varying":
                    np.testing.assert_allclose(local, (1 - hetero) * l + hetero * dd)
                if mode == "increment":
                    np.testing.assert_allclose(local - l, 0.25 * (dd - d), atol=1e-14)
                actual = weight * dd + (1 - weight) * local
                y = actor(net, fit, x, z, actual)[:, :, 0]
                delta = (dd - l)[:, None]
                residual = y - l[:, None]
                xx, xr, rr = [
                    float(np.mean(v)) for v in (delta**2, delta * residual, residual**2)
                ]
                err = c.rms(y - actual[:, None])
                ceiling = 0.0 if mode == "natural" else float(cap)
                model_ok = mode in ("natural", "clean", "constant")
                actual_leak = leak if mode == "constant" else 0.0
                for m in MARGINS:
                    tol = float(maximum + m)
                    point, span = estimate(xx, xr, rr, ceiling, tol)
                    ok = span is not None
                    lo, hi = span if ok else ("", "")
                    ref = mode != "gate"
                    inside = bool(ok and ref and lo - 1e-10 <= a <= hi + 1e-10)
                    valid = model_ok and err <= tol and actual_leak <= ceiling
                    if valid:
                        assert inside
                    yield dict(
                        seed=seed,
                        speed=reg,
                        mode=mode,
                        weight=a if ref else "",
                        padding=m,
                        budget=tol,
                        cap=ceiling,
                        leak=actual_leak if model_ok else "",
                        rms=err,
                        xx=xx,
                        xr=xr,
                        rr=rr,
                        point=point,
                        lo=lo,
                        hi=hi,
                        feasible=int(ok),
                        positive=int(ok and lo > 1e-10),
                        contains=int(inside) if ref else "",
                        valid=int(valid),
                        guarantee=int(max(0.0, a - ceiling) * np.sqrt(xx) > 2 * tol)
                        if model_ok
                        else "",
                        local_change=c.rms(local - l),
                        peak_leak=float(hetero.max()) if mode == "varying" else "",
                    )


def split(j):
    base = 8100 + 20 * j
    checks, cap, maximum = calibrate(base)
    return (
        [dict(split=j, **r) for r in checks],
        [
            dict(split=j, **r)
            for seed in range(base + 10, base + 13)
            for r in evaluate(seed, cap, maximum)
        ],
    )


def generate(out, jobs, pilot):
    out.mkdir(parents=True, exist_ok=False)
    checks, rows = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for first, second in pool.map(split, [99] if pilot else range(6)):
            checks += first
            rows += second
            print("complete split", first[0]["split"], flush=True)
    save(out / "checks.csv", checks)
    save(out / "cases.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    generate(args.destination, args.jobs, args.pilot)

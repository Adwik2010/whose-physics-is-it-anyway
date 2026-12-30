"""Boundary challenge. Uses the original calibrated estimator and same measured array schema."""

from challenge import h, c, actor, np, save
from pathlib import Path
import argparse


def cases(seed):
    params = h.fit(seed)
    net = c.train(seed, 0, 1)
    fit = c.fitlift(
        net, 0, c.states(np.random.default_rng([seed, 610]), 2048, "common")
    )[0]
    query, q, hist, _, order = h.twins(h.stream(seed, 88), (0.4, 1.0), 512)
    pred = h.predict(params, query, hist, order)
    d, l = pred["donor"][:, 0], pred["bridge"][:, 0]
    u, t, _ = query.T
    o = np.ones(len(u), int)
    x, z = c.encode((u, t, o, o, q[:, 0]))
    r = np.random.default_rng([seed, 152])
    for a in (0.0, 0.20, 0.225, 0.25, 0.275, 0.30):
        for case, leak in [
            ("natural", 0.0),
            ("clean", 0.0),
            ("leak", r.uniform(0, 0.25)),
            ("maximum", 0.25),
        ]:
            dd = d if case == "natural" else np.roll(d, 512)
            b = a + (1 - a) * leak
            signal = l + b * (dd - l)
            y = actor(net, fit, x, z, signal)[:, :, 0]
            gap = (dd - l)[:, None]
            res = y - l[:, None]
            yield (
                dict(
                    mode="natural" if case == "natural" else "write",
                    xx=np.mean(gap**2),
                    xr=np.mean(gap * res),
                    rr=np.mean(res**2),
                ),
                dict(
                    seed=seed,
                    case=case,
                    truth=a,
                    leak=leak,
                    error=c.rms(y - signal[:, None]),
                ),
            )


def generate(root, start, n):
    rows = []
    for seed in range(start, start + n):
        block = list(cases(seed))
        assert block[3][0] == block[13][0]
        rows.extend(block)
        print(seed, flush=True)
    np.random.default_rng(9001).shuffle(rows)
    save(
        root / "probes.csv",
        [dict(id="x%04d" % i, **a) for i, (a, b) in enumerate(rows)],
    )
    save(
        root / "truth.csv", [dict(id="x%04d" % i, **b) for i, (a, b) in enumerate(rows)]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    generate(args.destination, 6899 if args.pilot else 6900, 1 if args.pilot else 12)

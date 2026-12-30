"""Independent forced prediction comparison. See point.md."""

import integrated as g
from integrated import h, c, actor, np
import argparse, csv

MENU = np.array([0.0, 0.25, 1.0])


def measure(d, l, y, alpha, continuous=False):
    x = d - l
    slope = np.mean(x * (y - l)) / np.mean(x * x)
    est = float(np.clip(slope, 0.0, 1.0))
    pred = MENU[np.argmin(abs(slope - MENU))]
    gap = c.rms(x)
    return dict(
        truth=alpha,
        kind="uniform" if continuous else "menu",
        slope=slope,
        error=abs(est - alpha),
        call="" if continuous else pred,
        correct="" if continuous else int(pred == alpha),
        gap=gap,
        midpoint_possible=int(0.125 * gap <= 0.02),
        residual=c.rms(y - (l + alpha * x)),
    )


def block(seed):
    n = 512
    params = h.fit(seed)
    net = c.train(seed, 0, 1)
    fit = c.fitlift(
        net, 0, c.states(np.random.default_rng([seed, 610]), 2048, "common")
    )[0]
    weight = np.random.default_rng([seed, 8835]).uniform()
    for i, (reg, limits) in enumerate([("joint", (0.4, 1.0)), ("fast", (1.0, 1.16))]):
        query, q, hist, _, order = h.twins(h.stream(seed, 88 + i), limits, n)
        pred = h.predict(params, query, hist, order)
        d, l = pred["donor"][:, 0], pred["bridge"][:, 0]
        u, t, _ = query.T
        o = np.ones(len(u), dtype=int)
        x, z = c.encode((u, t, o, o, q[:, 0]))

        top = np.argsort(np.abs(d - l).reshape(2, n).mean(0), kind="stable")[-n // 4 :]
        top = np.r_[top, top + n]
        for ix, a in enumerate([*MENU, weight]):
            for case, leak in [("natural", 0.0), ("clean", 0.0), ("leaky", 0.25)]:
                dd = d if case == "natural" else np.roll(d, n)
                b = a + (1 - a) * leak
                y = actor(net, fit, x, z, b * dd + (1 - b) * l)[:, :, 0]
                for name, keep in (
                    [(case, slice(None)), ("top", top)]
                    if case == "natural"
                    else [(case, slice(None))]
                ):
                    yield dict(
                        seed=seed,
                        regime=reg,
                        case=name,
                        **measure(dd[keep, None], l[keep, None], y[keep], a, ix == 3),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.out, "x", newline="") as f:
        for i in range(a.n):
            rows = list(block(a.start + i))
            if not i:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
            f.flush()
            print(a.start + i, flush=True)

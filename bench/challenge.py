"""Separated calibration, label-free measurements, and key for the blinded study."""

import integrated as g
from integrated import h, c, actor, np
import argparse, csv
from pathlib import Path


def calibrate():
    r = np.random.default_rng(6599)
    for i in range(32):
        x, y = r.uniform(0.1, 0.3), r.uniform(0.6, 0.8)
        leak = r.uniform(0, 0.25)
        delivery = x + leak * (y - x)
        yield dict(kind="write", value=(delivery - x) / (y - x))
    for seed in range(6600, 6606):
        net = c.train(seed, 0, 1)
        fit = c.fitlift(
            net, 0, c.states(np.random.default_rng([seed, 610]), 2048, "common")
        )[0]
        for j in range(5):
            u = np.tile(r.uniform(0.4, 1.0, 512), 2)
            t = np.tile(r.uniform(-1.0, 1.0, 512), 2)
            q = r.uniform(0.25, 0.75, 1024)
            o = np.ones(len(u), int)
            x, z = c.encode((u, t, o, o, q))
            signal = u * q
            y = actor(net, fit, x, z, signal)[:, :, 0]
            yield dict(kind="decoder", value=c.rms(y - signal[:, None]))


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
    for ia, a in enumerate([0.0, *r.uniform(0.01, 0.99, 5)]):
        for case, leak in [
            ("natural", 0.0),
            ("clean", 0.0),
            ("leak", r.uniform(0, 0.25)),
        ]:
            dd = d if case == "natural" else np.roll(d, 512)
            delivered = l + leak * (dd - l)
            signal = a * dd + (1 - a) * delivered
            y = actor(net, fit, x, z, signal)[:, :, 0]
            res = y - l[:, None]
            gap = (dd - l)[:, None]
            yield (
                dict(
                    mode="natural" if case == "natural" else "write",
                    xx=np.mean(gap**2),
                    xr=np.mean(gap * res),
                    rr=np.mean(res**2),
                ),
                dict(
                    seed=seed,
                    rep=ia,
                    case=case,
                    truth=a,
                    leak=leak,
                    error=c.rms(y - signal[:, None]),
                ),
            )


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def generate(root, start, n):
    rows = []
    for seed in range(start, start + n):
        rows.extend(cases(seed))
        print(seed, flush=True)
    np.random.default_rng(6814).shuffle(rows)
    save(
        root / "input.csv", [dict(id="r%04d" % i, **a) for i, (a, b) in enumerate(rows)]
    )
    save(root / "key.csv", [dict(id="r%04d" % i, **b) for i, (a, b) in enumerate(rows)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    if a.calibrate:
        save(a.root / "calibrate.csv", list(calibrate()))
    else:
        generate(a.root, 6699 if a.pilot else 6700, 1 if a.pilot else 12)

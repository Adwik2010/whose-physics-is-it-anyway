"""Effect of access to paired codes. Same frozen parents as history and no evaluation-based tuning."""

import history as h
import numpy as np
import csv, argparse

SIZES = (32, 128, 512, 4096)
LAM = (1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 1.0)


def adaptive(x, y):
    n = len(x)
    center, mu = x.mean(0), y.mean(0)

    sd = max(float(np.sqrt(np.mean((x - center) ** 2))), 1e-10)
    f = (x - center) / sd

    u, s, v = np.linalg.svd(f, full_matrices=False)
    proj = u.T @ (y - mu)

    def criterion(l):
        hat = s * s / (s * s + n * l)
        error = y - mu - u @ (hat[:, None] * proj)
        return np.mean(error**2) / (1 - (1 + hat.sum()) / n) ** 2

    l = min(LAM, key=criterion)
    W = v.T @ ((s / (s * s + n * l))[:, None] * proj) / sd
    return lambda a: (a - center) @ W + mu, l


def scores(seed, fit):
    _, _, rec, head, _, enc, _, _ = fit
    _, hist = h.idle_pairs(h.stream(seed, 3))
    x = h.features(hist)
    y = h.forward(rec, x)[-1]
    models = dict(enc)

    models["bias12"] = h.network(h.stream(seed, 14), (4, 32, 12))
    for b in models["bias12"][1::2]:
        b[:] = h.stream(seed, 15 + len(b)).normal(0, 0.5, len(b))
    maps = {}
    for key, p in models.items():
        a = h.forward(p, x)[-1]
        for n in SIZES:
            maps[key, n] = adaptive(a[:n], y[:n])
    test, q, hist, redraw, _ = h.twins(h.stream(seed, 11), h.RANGES["fresh"])
    truth = h.response(test, q, h.TARGET_LOSS)
    for (key, n), (f, l) in maps.items():

        def pred(arr):
            z = f(h.forward(models[key], h.features(arr))[-1])
            return h.forward(head, h.joint(z, test), linear=True)[-1]

        yield dict(
            seed=seed,
            n=n,
            method=key,
            penalty=l,
            **h.score(truth, pred(hist), pred(redraw)),
        )


def save(path, items):
    with open(path, "x", newline="") as out:
        w = None
        for r in items:
            if w is None:
                w = csv.DictWriter(out, list(r))
                w.writeheader()
            w.writerow(r)
            out.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True, help="prefix, no extension")
    a = p.parse_args()
    fits = {s: h.fit(s) for s in range(a.start, a.start + a.n)}
    save(a.out + "_history.csv", (r for s, f in fits.items() for r in h.evaluate(s, f)))
    save(a.out + "_budget.csv", (r for s, f in fits.items() for r in scores(s, f)))

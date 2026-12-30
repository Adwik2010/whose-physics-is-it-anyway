"""Diagnostic rebound history. NumPy CPU only. See history.md for protocol."""

import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import csv
from pathlib import Path
import numpy as np


SOURCE_LOSS, TARGET_LOSS = 0.35, 0.05
TRAIN_STEPS, DISTILL_STEPS, BATCH = 2200, 1400, 128
CALIBRATION, PAIRS = 4096, 2048
RANGES = {"fresh": (0.4, 1.8), "faster": (1.8, 2.1)}


def stream(seed, part):
    return np.random.default_rng([seed, 9171, part])


def materials(rng, n):
    a = rng.choice([0.1, 0.425, 0.75], size=(n, 1))
    return a + rng.uniform(0, 0.15, (n, 1))


def diagnostic(rng, q):
    speed = rng.uniform(0.4, 1.8, q.shape)
    return np.column_stack((speed, q * speed, rng.uniform(-1, 1, (len(q), 2))))


def features(h):
    return (h - [1.1, 0.55, 0, 0]) / [0.7, 0.6, 1, 1]


def query(rng, n, contact=None, speeds=RANGES["fresh"]):
    v = rng.uniform(*speeds, n)
    u = rng.uniform(-1, 1, n)
    c = rng.integers(2, size=n) if contact is None else np.full(n, contact)
    return np.column_stack((v, u, c))


def response(x, q, loss):
    v, u, c = x.T
    return np.column_stack((v * ((q[:, 0] + 1) * c - 1), u * (1 - loss * c)))


def network(rng, dims):
    params = []
    for a, b in zip(dims, dims[1:]):
        params.extend((rng.normal(0, np.sqrt(2 / (a + b)), (a, b)), np.zeros(b)))
    return params


def forward(params, x, linear=False):
    layers = [x]
    for i in range(0, len(params), 2):
        a = layers[-1] @ params[i] + params[i + 1]
        layers.append(a if linear and i == len(params) - 2 else np.tanh(a))
    return layers


def backward(params, layers, grad, linear=False):
    grads = [None] * len(params)
    for j in reversed(range(len(layers) - 1)):
        if not (linear and j == len(layers) - 2):
            grad = grad * (1 - layers[j + 1] ** 2)
        grads[2 * j] = layers[j].T @ grad
        grads[2 * j + 1] = grad.sum(axis=0)
        grad = grad @ params[2 * j].T
    return grad, grads


class Adam:
    def __init__(self, params):
        self.params = params
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def update(self, grads, step, total):
        rate = 0.003 * (0.1 + 0.9 * (1 - step / total))
        rate *= np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
        for m, v, p, g in zip(self.m, self.v, self.params, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= rate * m / (np.sqrt(v) + 1.0e-8)


def joint(z, x):
    return np.column_stack((z, (x[:, 0] - 1.1) / 0.7, x[:, 1], 2 * x[:, 2] - 1))


def fit_parent(rng, loss):
    encoder = network(rng, (4, 32, 12))
    head = network(rng, (15, 48, 32, 2))
    opt = Adam(encoder + head)
    for i in range(1, TRAIN_STEPS + 1):
        q = materials(rng, BATCH)
        x = query(rng, BATCH)
        history = features(diagnostic(rng, q))
        target = response(x, q, loss)
        h = forward(encoder, history)
        p = forward(head, joint(h[-1], x), linear=True)
        inp, dh = backward(head, p, (p[-1] - target) / BATCH, linear=True)
        _, de = backward(encoder, h, inp[:, :12])
        opt.update(de + dh, i, TRAIN_STEPS)
    return encoder, head


def nonlinear(rng, f, target):
    """Direct history to recipient code. No donor information used."""
    params = network(rng, (4, 32, 12))
    opt = Adam(params)
    for i in range(1, DISTILL_STEPS + 1):
        ix = rng.integers(len(f), size=BATCH)
        h = forward(params, f[ix])
        _, grads = backward(params, h, (h[-1] - target[ix]) / BATCH)
        opt.update(grads, i, DISTILL_STEPS)
    return params


def ridge(x, y):
    a, b = x.mean(axis=0), y.mean(axis=0)
    u = x - a
    beta = np.linalg.solve(
        u.T @ u / len(x) + 1.0e-6 * np.eye(u.shape[1]), u.T @ (y - b) / len(x)
    )
    return lambda z: (z - a) @ beta + b


def idle_pairs(rng):
    q = materials(rng, CALIBRATION)
    x = query(rng, len(q), contact=0)
    assert np.array_equal(response(x, q, SOURCE_LOSS), response(x, q, TARGET_LOSS))
    return x, diagnostic(rng, q)


def fit(seed):
    source, sh = fit_parent(stream(seed, 1), SOURCE_LOSS)
    receiver, rh = fit_parent(stream(seed, 2), TARGET_LOSS)
    same, _ = fit_parent(stream(seed, 8), TARGET_LOSS)
    _, h = idle_pairs(stream(seed, 3))
    f = features(h)
    target = forward(receiver, f)[-1]
    random = network(stream(seed, 4), (4, 32, 12))
    wide = network(stream(seed, 5), (4, 128))
    biased = [wide[0], stream(seed, 7).normal(0, 0.5, 128)]
    distilled = nonlinear(stream(seed, 6), f, target)
    encoders = {
        "bridge": source,
        "same_law": same,
        "random": random,
        "wide_random": wide,
        "wide_bias": biased,
        "raw": [],
    }
    maps = {k: ridge(forward(p, f)[-1], target) for k, p in encoders.items()}
    return source, sh, receiver, rh, distilled, encoders, maps, target.mean(axis=0)


def twin_history(rng, q):
    base = diagnostic(rng, q[: len(q) // 2])
    both = np.vstack((base, base))
    both[:, 1] = q[:, 0] * both[:, 0]
    return both


def twins(rng, speeds, pairs=PAIRS):
    base = query(rng, pairs, 1, speeds)
    d = rng.uniform(0.10, 0.225, (pairs, 1))
    q = np.vstack((0.5 - d, 0.5 + d))
    x = np.vstack((base, base))
    h = twin_history(rng, q)
    redraw = twin_history(rng, q)
    return x, q, h, redraw, rng.permutation(2 * pairs)


def predict(fitted, x, h, order):
    source, sh, receiver, rh, distilled, encoders, maps, avg = fitted
    f = features(h)
    z = {k: maps[k](forward(p, f)[-1]) for k, p in encoders.items()}
    z["teacher"] = forward(receiver, f)[-1]
    z["direct_mlp"] = forward(distilled, f)[-1]
    z["mean_code"] = np.broadcast_to(avg, z["bridge"].shape)
    z["permuted"] = z["bridge"][order]
    z["swapped"] = np.roll(z["bridge"], len(x) // 2, axis=0)
    pred = {k: forward(rh, joint(t, x), linear=True)[-1] for k, t in z.items()}
    pred["donor"] = forward(sh, joint(forward(source, f)[-1], x), linear=True)[-1]
    pred["analytic"] = response(x, h[:, 1:2] / h[:, :1], TARGET_LOSS)
    pred["no_history"] = response(x, np.full((len(x), 1), 0.5), TARGET_LOSS)
    return pred


def score(y, pred, redraw):
    n = len(y) // 2
    delta = y[n:, 0] - y[:n, 0]
    diff = pred[n:, 0] - pred[:n, 0]
    power = np.mean(delta**2)
    mse = np.mean((pred[:, 0] - y[:, 0]) ** 2)
    return dict(
        floor=power / 4,
        mse=mse,
        ratio=4 * mse / power,
        gain=np.mean(delta * diff) / power,
        effect_err=np.sqrt(np.mean((diff - delta) ** 2) / power),
        nuisance=np.sqrt(np.mean((redraw[:, 0] - pred[:, 0]) ** 2) / power),
        tangent_mse=np.mean((pred[:, 1] - y[:, 1]) ** 2),
    )


def passes(rows):
    """Apply to one block and one speed split. Use fresh for primary counts."""
    by_method = {r["method"]: r for r in rows}
    b, p, s = (by_method[k] for k in ("bridge", "permuted", "swapped"))
    return bool(
        float(b["ratio"]) <= 0.1
        and abs(float(b["gain"]) - 1) <= 0.15
        and float(b["effect_err"]) <= 0.20
        and float(b["nuisance"]) <= 0.15
        and float(b["tangent_mse"]) <= 0.002
        and float(p["ratio"]) >= 1
        and abs(float(p["gain"])) <= 0.10
        and float(s["gain"]) <= -0.85
    )


def evaluate(seed, fitted):
    for i, (split, limits) in enumerate(RANGES.items()):
        x, q, h, redraw, order = twins(stream(seed, 11 + i), limits)
        y = response(x, q, TARGET_LOSS)
        a = predict(fitted, x, h, order)
        b = predict(fitted, x, redraw, order)
        for k in a:
            yield dict(seed=seed, split=split, method=k, **score(y, a[k], b[k]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start, args.start + args.n)
    frozen = [fit(seed) for seed in seeds]
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = None
        for seed, fitted in zip(seeds, frozen):
            for row in evaluate(seed, fitted):
                if writer is None:
                    writer = csv.DictWriter(out, list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()

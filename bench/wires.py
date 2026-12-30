"""Wired attribution audit. Run with one BLAS thread. See wires.md."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path
import numpy as np


def collide(j, u, t, mu):
    """Normal and signed tangent velocities after a unit-mass impact."""
    return np.stack([j - u, np.sign(t) * np.maximum(abs(t) - mu * j, 0)], axis=-1)


def norm(a):
    return np.sqrt(np.mean(a**2))


def signed(a, delta):
    """Signed gain relative to a paired reference contrast."""
    return np.sum(a * delta) / np.sum(delta**2)


def diagnose(y, u, t, mu, j0, j1, *, isolated=False, any_context=False):
    """Diagnose from external arrays alone. See wires.md for intervention contract.

    y[mask,friction,row,component], masks 0..7, bits donor/local/shadow.
    mu[friction,row], all other physical inputs shaped [row].
    """
    y, u, t, mu, j0, j1 = [np.asarray(x, dtype=float) for x in (y, u, t, mu, j0, j1)]
    n = u.size
    if (
        any(a.shape != (n,) for a in (u, t, j0, j1))
        or mu.shape != (2, n)
        or y.shape != (8, 2, n, 2)
    ):
        raise ValueError("Expected y(8,2,N,2), mu(2,N) and vectors(N)")
    if not isolated:
        return dict(verdict="abstain", reason="unverified")
    if not n or not all(np.isfinite(x).all() for x in (y, u, t, mu, j0, j1)):
        return dict(verdict="abstain", reason="incomplete")
    if any(np.max(np.abs(x)) > 1e60 for x in (y, u, t, mu, j0, j1)):
        return dict(verdict="abstain", reason="numerical_range")
    delta = j1 - j0
    scale = norm(delta)
    if scale < 1e-8:
        return dict(verdict="abstain", reason="no_gap")

    jp = u + y[..., 0].mean(axis=1)
    fitted = collide(np.broadcast_to(jp[:, None], (8, 2, n)), u, t, mu)
    err = (
        max(
            np.max(np.sqrt(np.mean((y - fitted) ** 2, axis=2))),
            norm(jp[0] - j0),
            norm(jp[7] - j1),
        )
        / scale
    )
    support = min(norm(fitted[k, 1, :, 1] - fitted[k, 0, :, 1]) for k in (0, 7)) / scale
    effect = [signed(jp[k + 1] - jp[k], delta) for k in (0, 2, 4, 6)]
    score = max(effect) if any_context else effect[0]
    stats = dict(
        score=score,
        donor=effect[0],
        local=signed(jp[2] - jp[0], delta),
        shadow=signed(jp[4] - jp[0], delta),
        donor_max=max(effect),
        donor_min=min(effect),
        residual=err,
        friction_support=support,
    )
    if err > 0.06 or support < 0.10:
        return dict(verdict="abstain", reason="specificity", **stats)
    if min(effect if any_context else effect[:1]) < -0.04:
        return dict(verdict="abstain", reason="reversed", **stats)
    if 0.04 < score < 0.12:
        return dict(verdict="abstain", reason="margin", **stats)
    return dict(verdict="yes" if score >= 0.12 else "no", reason="scored", **stats)


TRUTH = {
    "donor": (1, 1),
    "code": (0, 0),
    "shadow": (0, 0),
    "mix": (1, 1),
    "weak": (1, 1),
    "borderline": (1, 1),
    "majority": (0, 1),
}


def route(graph, d, l, s):
    if graph == "donor":
        return d
    if graph == "code":
        return l
    if graph == "shadow":
        return s
    if graph == "majority":
        return np.median(np.stack([d, l, s]), axis=0)
    return l + {"mix": 0.25, "weak": 0.02, "borderline": 0.08}[graph] * (d - l)


def factorial(graph, u, t, mu, j0, j1, *, leak=0.0, damage=False):
    results = []
    for mask in range(8):
        d, l, s = [j1 if mask & bit else j0 for bit in (1, 2, 4)]
        l = l + leak * (d - l)
        chosen = route(graph, d, l, s)
        m = mu + 0.14 if damage and mask & 1 else mu
        results.append(collide(np.broadcast_to(chosen, m.shape), u, t, m))
    return np.asarray(results)


def scenes(rng, pairs):

    def draw(a, b):
        return np.repeat(rng.integers(a, b, pairs) / 1024, 2)

    u = draw(512, 2561)
    t = draw(-3072, 3073)
    mu = np.array([draw(65, 145), draw(280, 385)])
    lo, hi = draw(80, 340), draw(650, 950)
    e = np.where(np.arange(2 * pairs) % 2, hi, lo)
    h = 2.0 ** rng.integers(-1, 2, e.size)
    return u, t, mu, e, np.stack([h, e * h], axis=1)


def partner(x):
    return x[np.arange(len(x)) ^ 1]


def features(u, c):
    return np.column_stack([u, c, (1 + c) * u])


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return np.sum((a.T @ b) ** 2) / np.sqrt(
        np.sum((a.T @ a) ** 2) * np.sum((b.T @ b) ** 2)
    )


def experiment(seed):
    """Generate calibration and held-out tensors once. All observers share them."""
    rng = np.random.default_rng(seed)
    qd, qr = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
    cu, _, _, ce, _ = scenes(rng, 128)
    shared = features(cu, ce)
    x, z = shared @ qd, shared @ qr
    if np.linalg.matrix_rank(x) < 3:
        raise ValueError("Calibration features must have full rank")
    stitch = np.linalg.lstsq(x, z, rcond=None)[0]
    probe = np.linalg.lstsq(x, shared[:, 2], rcond=None)[0]

    reduced = np.column_stack([np.ones_like(cu), cu, ce])
    probe_uc = np.linalg.lstsq(reduced, shared[:, 2], rcond=None)[0]
    u, t, mu, e, history = scenes(rng, 256)
    c = history[:, 1] / history[:, 0]
    zd = features(u, c) @ qd
    zr = features(u, partner(e)) @ qr
    reduced_prediction = np.column_stack([np.ones_like(u), u, c]) @ probe_uc

    decoded = np.rint(zd @ stitch @ qr.T * 2**20) / 2**20
    d = features(u, c)[:, 2]
    l = u * (1 + c)
    s = (1 + e.copy()) * u
    j1 = partner(s)
    h1 = partner(history)
    changed = h1[:, 1] / h1[:, 0]
    target = collide(s, u, t, mu[0])
    noise = (
        rng.normal(size=(8, 2, len(u), 2)) * 0.015 * abs(j1 - s)[None, None, :, None]
    )
    return dict(
        u=u,
        t=t,
        mu=mu,
        c=c,
        zd=zd,
        zr=zr,
        history=history,
        decoded=decoded,
        d=d,
        l=l,
        s=s,
        j1=j1,
        changed=changed,
        probe=zd @ probe,
        reduced=reduced_prediction,
        target=target,
        noise=noise,
    )


def observations(a, graph):
    u, t, mu, c = [a[k] for k in ("u", "t", "mu", "c")]
    s, d, l, decoded = [a[k] for k in ("s", "d", "l", "decoded")]

    def run(impulse, code):
        return collide(route(graph, impulse, (1 + code) * u, s), u, t, mu[0])

    return dict(
        zd=a["zd"],
        zr=a["zr"],
        history=a["history"],
        d=d,
        l=l,
        s=s,
        probe=a["probe"],
        probe_uc=a["reduced"],
        output=run(d, c),
        stitched=run(decoded[:, 2], decoded[:, 1]),
        target=a["target"],
        alternate=partner(a["target"]),
        u=u,
        t=t,
        mu=mu,
    )


def ordinary(obs):
    gap = norm(obs["alternate"] - obs["target"])

    def classify(score, passes):
        return dict(score=score, verdict="yes" if passes else "no", reason="scored")

    similarity = cka(obs["zd"], obs["zr"])
    out = dict(cka=classify(similarity, similarity >= 0.80))
    for key in ("probe", "probe_uc"):
        fit = 1.0 - np.mean((obs[key] - obs["d"]) ** 2) / np.var(obs["d"])
        out[key] = classify(fit, fit >= 0.95)
    for name, key in [("direct", "output"), ("stitch", "stitched")]:
        loss = norm(obs[key] - obs["target"]) / gap
        out[name] = classify(loss, loss <= 0.05)
    return out


def dependence(y1, obs):
    score = signed(
        y1[:, 0] - obs["output"][:, 0], obs["alternate"][:, 0] - obs["target"][:, 0]
    )
    return dict(verdict="yes" if score >= 0.12 else "no", score=score, reason="scored")


def count(verdict, truth):
    return dict(
        tp=int(truth and verdict == "yes"),
        fn=int(truth and verdict == "no"),
        fp=int(not truth and verdict == "yes"),
        tn=int(not truth and verdict == "no"),
        abstain=int(verdict == "abstain"),
    )


def block(seed):
    a = experiment(seed)
    u, t, mu, j0, j1 = [a[k] for k in ("u", "t", "mu", "s", "j1")]
    reference = None
    for graph, (primary, secondary) in TRUTH.items():
        obs = observations(a, graph)
        if reference is None:
            reference = obs
        if not all(np.array_equal(obs[k], reference[k]) for k in reference):
            raise AssertionError("natural observations differ")
        out = ordinary(obs)
        for name, code in [("shuffle", a["changed"]), ("code_edit", partner(a["c"]))]:
            j = route(graph, (1 + code) * u, u * (1 + code), j0)
            out[name] = dependence(collide(j, u, t, mu[0]), obs)
        args = u, t, mu, j0, j1
        clean = factorial(graph, *args)
        out["factorial"] = diagnose(clean, *args, isolated=True)
        out["factorial_any"] = diagnose(clean, *args, isolated=True, any_context=True)
        out["noisy"] = diagnose(clean + a["noise"], *args, isolated=True)
        bad = factorial(graph, *args, leak=0.25)
        out["leak"] = diagnose(bad, *args, isolated=True)
        out["unverified"] = diagnose(bad, *args)
        out["damage"] = diagnose(
            factorial(graph, *args, damage=True), *args, isolated=True
        )
        zero = np.zeros_like(u)
        zargs = -u, t, mu, zero, zero
        out["zero"] = diagnose(factorial(graph, *zargs), *zargs, isolated=True)
        for method, result in out.items():
            truth = secondary if method == "factorial_any" else primary
            if method == "zero":
                truth = 0
            yield dict(
                seed=seed,
                graph=graph,
                method=method,
                truth=truth,
                **result,
                **count(result["verdict"], truth),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.n <= 0:
        p.error("--n must be positive")
    rows = [r for seed in range(args.start, args.start + args.n) for r in block(seed)]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

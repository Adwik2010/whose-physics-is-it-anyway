"""Two-stage contact and matched dense control. Each fit consumes only final velocity labels."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import argparse, csv, time


def states(r, n, regime):
    u = r.uniform(*((1.0, 1.16) if regime == "fast" else (0.25, 1.0)), n)
    t = r.uniform(-1.3, 1.3, n)
    m = r.integers(3, size=n)
    w = r.integers(3, size=n)
    if regime in ("common", "thin"):
        m[:] = w[:] = 0
    elif regime != "train":
        m[:] = w[:] = 1
    a = r.uniform(0.12, 0.99, n) if regime != "thin" else np.full(n, 0.55)
    return u, t, m, w, a


def truth(s, i, j):
    u, t, m, w, a = s
    e = np.choose(
        m,
        [
            a,
            0.24 + 0.09 * u if not i else 0.95 - 0.08 * u,
            0.61 - 0.04 * u if not i else 0.54 + 0.05 * u,
        ],
    )
    mu = np.choose(w, [0.0, 0.08 if not j else 0.43, 0.22 if not j else 0.29])
    x = u * e
    return np.column_stack((x, np.sign(t) * np.maximum(abs(t) - mu * (x + u), 0)))


def encode(s):
    u, t, m, w, a = s

    def sensor(v, grid):
        return np.exp(-0.5 * ((v[:, None] - grid) / 0.23) ** 2)

    U = sensor(u, np.linspace(0.05, 1.35, 9))
    T = sensor(t, np.linspace(-1.5, 1.5, 15))
    X = np.column_stack((U, (m == 0) * (a - 0.55) * 2, m == 1, m == 2))
    Z = np.column_stack((U, T, w == 1, w == 2))
    return X, Z


def swap(x, flip):
    if not flip:
        return x
    v = x.copy()
    v[:, [-1, -2]] = v[:, [-2, -1]]
    return v


def init(r, k):
    dims = [
        (38 if k == 0 else 12, 40),
        (40, k or 16),
        (k or 16, 1),
        ((k + 26) if k else 16, 48),
        (48, 32),
        (32, 1),
    ]
    p = []
    for a, b in dims:
        p.extend([r.normal(size=(a, b)) * (2 / (a + b)) ** 0.5, np.zeros(b)])
    return [m.astype("f") for m in p]


def prefix(p, k, x, z):
    a, b, c, d = p[:4]
    f = x if k else np.column_stack((x, z))
    g = np.tanh(f @ a + b)
    return f, g, g @ c + d


def suffix(p, k, h, z):
    a, b, c, d, e, f, g, j = p[4:]
    l = np.column_stack((h, z)) if k else h
    q = np.tanh(l @ c + d)
    v = np.tanh(q @ e + f)
    return l, q, v, np.column_stack((h @ a + b, v @ g + j))


def grad(p, k, x, z, y):
    f, g, h = prefix(p, k, x, z)
    l, q, v, pred = suffix(p, k, h, z)
    a, b, c, d, w, j, b1, j1, b2, j2, b3, j3 = p
    dn, dt = np.split((pred - y) / len(x), 2, axis=1)
    dp = dt @ b3.T * (1 - v * v)
    dq = dp @ b2.T * (1 - q * q)
    dh = dn @ w.T + dq @ b1[: h.shape[1]].T
    dg = dh @ c.T * (1 - g * g)
    ans = []
    for xx, dy in [(f, dg), (g, dh), (h, dn), (l, dq), (q, dp), (v, dt)]:
        ans.extend([xx.T @ dy, dy.sum(0)])
    return ans


def train(seed, k, i, steps=2300):
    r = np.random.default_rng([seed, 40 + i, k])
    p = init(r, k)
    s = states(r, 12288, "train")
    x, z = [v.astype("f") for v in encode(s)]
    y = truth(s, i, i).astype("f")
    m = [np.zeros_like(v) for v in p]
    q = [np.zeros_like(v) for v in p]
    for t in range(1, steps + 1):
        idx = r.integers(len(x), size=128)
        gs = grad(p, k, x[idx], z[idx], y[idx])
        rate = (
            0.003
            * (1 if t <= steps * 0.7 else 0.25)
            * (1 - 0.999**t) ** 0.5
            / (1 - 0.9**t)
        )
        for l, g in enumerate(gs):
            m[l] *= 0.9
            m[l] += 0.1 * g
            q[l] *= 0.999
            q[l] += 0.001 * g * g
            p[l] -= rate * m[l] / (np.sqrt(q[l]) + 1e-8)
    return [v.astype(float) for v in p]


def bridge(a, b, k, s):
    x, z = encode(s)
    h = prefix(a, k, x, z)[-1]
    q = prefix(b, k, x, z)[-1]
    hc = h - h.mean(0)
    w = np.linalg.solve(
        hc.T @ hc + np.eye(h.shape[1]) * len(x) * 1.0e-5, hc.T @ (q - q.mean(0))
    )
    return w, q.mean(0) - h.mean(0) @ w


def run(p, k, x, z):
    h = prefix(p, k, x, z)[-1]
    return suffix(p, k, h, z)[-1]


def basis(x, n):

    z = x[:, :9]
    return np.column_stack([np.ones(len(x)), z, n, z * n, n * n, z * n * n, n**3])


def fitlift(b, k, s):
    x, z = encode(s)
    h = prefix(b, k, x, z)[-1]
    n = h @ b[4] + b[5]
    g = basis(x, n)
    I = np.eye(g.shape[1])
    I[0, 0] = 0
    W = np.linalg.solve(
        g.T @ g + 1e-6 * len(g) * I, g.T @ np.column_stack([h, x[:, -3]])
    )
    v = (n - n.mean()).T @ h
    return W, v / (v @ b[4])


def correct(b, h, y, v):
    return h + (y - h @ b[4] - b[5]) @ v


def predict(a, b, k, maps, lift, s, do_m, do_w):
    u, t, m, w, v = s
    x, z = encode(s)

    xx, zz = swap(x, do_m), swap(z, do_w)
    h = prefix(a, k, xx, z)[-1]
    d = suffix(a, k, h, z)[-1]
    r = run(b, k, x, zz)
    out = {"donor": d, "receiver": r, "paste": np.column_stack((d[:, 0], r[:, 1]))}
    for name, (W, c) in maps.items():
        hb = h @ W + c
        out[name] = suffix(b, k, hb, zz)[-1]

        if name == "ridge":
            err = d[:, :1] - (hb @ b[4] + b[5])
            lifted = hb + err @ b[4].T / np.sum(b[4] ** 2)
            out["clamp"] = suffix(b, k, lifted, zz)[-1]
            fit, vec = lift
            Q = fit[:, :-1]
            proxy = x.copy()
            proxy[:, -3] = np.clip(basis(x, d[:, :1]) @ fit[:, -1], -0.86, 0.88)
            proxy[:, -2:] = 0
            out["replay"] = run(b, k, proxy, zz)

            hr = prefix(b, k, x, zz)[-1]
            fd = basis(x, d[:, :1]) @ Q
            fr = basis(x, r[:, :1]) @ Q
            anchors = {"cov": hb, "lift": fd, "nativefix": hr, "shift": hr + fd - fr}
            for method, anchor in anchors.items():
                hidden = correct(b, anchor, d[:, :1], vec)
                out[method] = suffix(b, k, hidden, zz)[-1]
                assert np.allclose(out[method][:, 0], d[:, 0], atol=1e-10, rtol=0)

    H = prefix(a, k, x, z)[-1]
    fixed = H @ a[4] + a[5]
    out["lockshift"] = suffix(
        b, k, correct(b, hr + basis(x, fixed) @ Q - fr, fixed, vec), zz
    )[-1]
    W, c = maps["ridge"]
    out["lock"] = suffix(b, k, H @ W + c, zz)[-1]

    grid = np.linspace(0.12, 0.99, 17)
    gx = np.tile(x, (len(grid), 1))
    gx[:, -3] = np.repeat((grid - 0.55) * 2, len(u))
    gx[:, -2:] = 0
    bank = run(b, k, gx, np.tile(zz, (len(grid), 1))).reshape(len(grid), len(u), 2)
    idx = np.argmin(abs(bank[:, :, 0] - d[:, 0]), axis=0)
    picked = bank[idx, np.arange(len(u))]
    out["search"] = np.column_stack((d[:, 0], picked[:, 1]))

    order = bank[:, :, 0].argsort(axis=0)
    ii = np.arange(len(u))
    rank = (bank[:, :, 0] < d[:, 0]).sum(axis=0).clip(1, len(grid) - 1)
    lo, hi = bank[order[rank - 1, ii], ii], bank[order[rank, ii], ii]
    alpha = np.clip(
        (d[:, 0] - lo[:, 0]) / np.maximum(hi[:, 0] - lo[:, 0], 1.0e-10), 0, 1
    )
    out["interp"] = np.column_stack((d[:, 0], lo[:, 1] + alpha * (hi[:, 1] - lo[:, 1])))
    return out


def rms(a):
    return np.mean(a * a) ** 0.5


def assess(p, y):

    e = p - y
    dM = y[1] - y[0]
    dF = y[:, 1] - y[:, 0]
    jt = lambda x: x[1, 1] - x[0, 1] - x[1, 0] + x[0, 0]
    return dict(
        normal=rms(e[:, :, :, 0]),
        tangent=rms(e[:, :, :, 1]),
        base=rms(e[0, 0]),
        m_err=rms(e[1] - e[0]) / rms(dM),
        f_err=rms(e[:, 1] - e[:, 0]) / rms(dF),
        couple=rms(e[1, :, :, 1] - e[0, :, :, 1]) / rms(dM[:, :, 1]),
        interaction=rms(jt(e)[:, 1]) / rms(jt(y)[:, 1]),
        joint=np.mean(np.all(abs(e) <= 0.05, axis=(0, 1, 3))),
        m_scale=rms(dM),
        f_scale=rms(dF),
        couple_scale=rms(dM[:, :, 1]),
        inter_scale=rms(jt(y)[:, 1]),
    )


def block(seed, arch=(1, 16, 0), n=512, steps=2300):
    for k in arch:
        nets = [train(seed, k, i, steps) for i in range(2)]
        for i in range(2):
            a, b = nets[:: 1 if i == 0 else -1]
            r = np.random.default_rng([seed, 600])
            shared = states(r, 2048, "common")
            maps = {
                "ridge": bridge(a, b, k, shared),
                "thin": bridge(a, b, k, states(r, 2048, "thin")),
            }
            lift = fitlift(b, k, shared)
            for regime in ["common", "joint", "fast"]:
                s = states(r, n, regime)
                u, t, m, w, v = s
                outcomes = {}
                for l in range(2):
                    for j in range(2):
                        estimates = predict(a, b, k, maps, lift, s, l, j)
                        sl = (u, t, m * (1 + l), w * (1 + j), v)
                        estimates["target"] = truth(sl, i, 1 - i)
                        estimates["native"] = truth((u, t, sl[2], w, v), i, i)
                        for key, val in estimates.items():
                            outcomes.setdefault(key, []).append(val)
                data = {
                    key: np.array(a).reshape(2, 2, n, 2) for key, a in outcomes.items()
                }
                y = data.pop("target")
                native = data.pop("native")
                for name, p in data.items():
                    if regime == "common":
                        met = dict(
                            normal=rms((p - y)[:, :, :, 0]),
                            tangent=rms((p - y)[:, :, :, 1]),
                            base=rms(p - y),
                        )
                    else:
                        met = assess(p, y)
                    yield dict(
                        seed=seed,
                        width=k,
                        direction=i,
                        regime=regime,
                        method=name,
                        parent_n=rms((native - data["donor"])[:, :, :, 0]),
                        parent_t=rms((native - data["donor"])[:, :, :, 1]),
                        **met,
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.out, "x", newline="") as f:
        t0 = time.perf_counter()
        for seed in range(args.start, args.start + args.n):
            rows = list(block(seed))
            if seed == args.start:
                wr = csv.DictWriter(f, fieldnames=max(rows, key=len).keys())
                wr.writeheader()
            wr.writerows(rows)
            f.flush()
            print(seed, round(time.perf_counter() - t0, 2), flush=True)

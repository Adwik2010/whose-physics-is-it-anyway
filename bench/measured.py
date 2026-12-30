"""Out-of-domain test on released steel-plate impact measurements. See measured.md."""

import history as h
import csv, itertools, sys
from pathlib import Path
import numpy as np

S = 11.5


def read():
    with open(Path(__file__).with_name("sliotar.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["condition"] == "Full"]
    ids = sorted({r["ball"] for r in rows})
    assert len(ids) == 9

    def select(ball, s):
        rr = [r for r in rows if r["ball"] == ball and float(r["nominal_mps"]) == s]
        assert len(rr) == 5
        return rr

    assert all(
        max(r["date"] for r in select(b, 5)) < min(r["date"] for r in select(b, 20))
        for b in ids
    )

    def values(s, k):
        return np.array([[float(r[k]) for r in select(b, s)] for b in ids])

    u, v = values(5, "impact_mps"), values(20, "impact_mps")
    assert 0.4 <= u.min() / S and v.max() / S <= 1.8
    return ids, u, values(5, "rebound_mps"), v, values(20, "rebound_mps")


def evaluate():
    ids, u, b, v, y = read()

    i, j, k, l = np.indices((9, 9, 5, 5)).reshape(4, -1)
    obs = np.stack([u[j, l] / S, b[j, l] / S, 0.0 * i, 0.0 * i], axis=1)
    x = np.stack([v[i, k] / S, 0.0 * i, 1.0 + 0.0 * i], axis=1)
    methods = ["bridge", "wide_bias", "raw", "teacher", "analytic", "no_history"]
    a = {m: np.zeros((9, 9, 5)) for m in methods}
    for seed in range(5000, 5008):
        fitted = h.fit(seed)
        p = h.predict(fitted, x, obs, np.arange(len(x)))
        for m in methods:
            a[m] += p[m][:, 0].reshape(9, 9, 5, 5).mean(3) * S / 8
    assert np.allclose(a["analytic"], v[:, None, :] * (b / u).mean(1)[None, :, None])
    idx = np.arange(len(ids))
    permutations = np.array(list(itertools.permutations(idx)), dtype="int8")

    def other(x):
        return (x.sum() - x) / 8

    detailed = []
    summary = []

    def log(name, p, assignment=None):
        errors = p - y
        mse = np.mean(errors**2, axis=1)

        def stats(e):
            return dict(rmse=np.sqrt(np.mean(e**2)), bias=np.mean(e))

        totals = dict(method=name, **stats(errors))
        rows = [dict(method=name, ball=ids[i], **stats(errors[i])) for i in idx]
        if assignment is not None:
            losses = np.mean((assignment - y[:, None, :]) ** 2, axis=2)
            unmatched = (losses.sum(1) - mse) / 8
            diff = mse - unmatched
            assert abs(diff.sum()) < 1.0e-9 or name != "no_history"
            perms = losses[idx, permutations].mean(1)
            totals.update(
                unmatched_mse=unmatched.mean(),
                mse_delta=diff.mean(),
                better=int((diff < -1.0e-10).sum()),
                perm_lower=int((perms < mse.mean() - 1.0e-10).sum()),
                perm_ties=int((abs(perms - mse.mean()) <= 1.0e-10).sum()),
            )
            for r, z, d in zip(rows, unmatched, diff):
                r.update(unmatched_mse=z, mse_delta=d)
        detailed.extend(rows)
        summary.append(totals)

    for m in methods:
        p = a[m][idx, idx]
        log(m, p, a[m])
        adj = other(((y - p) / v).mean(1))
        log("adjusted_" + m, p + v * adj[:, None])
    low = (b / u).mean(1)
    high = (y / v).mean(1)
    log("other_mean", v * other(high)[:, None])
    X = np.column_stack([np.ones(9), low])
    mapq = np.array(
        [
            X[i] @ np.linalg.lstsq(X[idx != i], high[idx != i], rcond=None)[0]
            for i in idx
        ]
    )
    log("other_ols", v * mapq[:, None])
    return {"measured": summary, "by_ball": detailed}


if __name__ == "__main__":
    import analyze

    out = evaluate()
    analyze.save(Path(sys.argv[1]), out)
    for r in out["measured"]:
        print(r["method"], round(r["rmse"], 4))

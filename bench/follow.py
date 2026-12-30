"""Supplemental results. Reconstruct after the primary analysis."""

import analyze as a
import numpy as np
import csv
from pathlib import Path
import math


def read(file):
    with open(file, newline="") as f:
        return list(csv.DictReader(f))


def collect(tmp, dest):
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in ("response", "identification"):
        out[k] = read(tmp / "i0" / (k + ".csv")) + read(tmp / "i1" / (k + ".csv"))
    out["mixed"] = read(tmp / "m0.csv") + read(tmp / "m1.csv")
    a.save(dest, out)


def project(row, oracle=False):
    r = dict(row)
    num = lambda k: float(r[k])
    den = num("inter_scale") ** 2
    q = (1 - (0 if oracle else num("interaction") ** 2)) * den
    if oracle:
        r["normal"] = 0.0
    for k, scale in [
        ("tangent", 16),
        ("m_err", 8 * num("m_scale") ** 2),
        ("f_err", 8 * num("f_scale") ** 2),
        ("couple", 4 * num("couple_scale") ** 2),
    ]:
        r[k] = math.sqrt(max(0, (0 if oracle else num(k) ** 2) + q / scale))
    return r


def summaries(root, contact):
    p = read(root / "response.csv")
    b = read(root / "identification.csv")
    m = read(root / "mixed.csv")
    assert len(p) == 16 * 18 and len(b) == 16 * 192 and len(m) == 16 * 48
    for rows, start in [(p, 6000), (b, 6000), (m, 6200)]:
        assert sorted(set(int(r["seed"]) for r in rows)) == list(
            range(start, start + 16)
        )
    ix = np.random.default_rng(861).integers(16, size=(10000, 16))

    def summarize(rows, keys, vals):
        res = []
        for kk, rr in a.group(rows, keys).items():
            row = dict(zip(keys, kk))
            for field in vals:
                if rr[0][field] == "":
                    assert all(r[field] == "" for r in rr)
                    continue
                arr = np.array(
                    [
                        np.mean([float(r[field]) for r in g])
                        for g in a.group(rr, ["seed"]).values()
                    ]
                )
                assert arr.shape == (16,)
                row[field] = arr.mean()
                row[field + "_lo"], row[field + "_hi"] = np.quantile(
                    arr[ix].mean(1), [0.025, 0.975]
                )
            res.append(row)
        return res

    out = {
        "responses": summarize(
            p,
            ["regime", "method", "alpha"],
            [
                "normal",
                "tangent",
                "m_err",
                "f_err",
                "interaction",
                "gate",
                "total",
                "inter_scale",
            ],
        ),
        "strata": summarize(
            m, ["group", "method"], ["tangent", "error", "scale", "slope", "relative"]
        ),
    }
    out["both"] = []
    for reg in ["joint", "fast"]:
        for tol in [1.0, 0.75, 0.50]:
            rr = [
                r
                for r in p
                if r["method"] == "actual"
                and r["regime"] == reg
                and float(r["alpha"]) != 0.25
            ]
            g = list(a.group(rr, ["seed"]).values())
            assert len(g) == 16 and all(len(v) == 2 for v in g)
            out["both"].append(
                dict(
                    regime=reg,
                    tol=tol,
                    passed=sum(
                        all(int(r["gate"]) and float(r["interaction"]) < tol for r in v)
                        for v in g
                    ),
                    mixed_only=sum(
                        all(float(r["interaction"]) < tol for r in v) for v in g
                    ),
                    total=sum(all(int(r["total"]) for r in v) for v in g),
                )
            )
    out["bounds"] = []
    keys = ["regime", "read", "tol", "kind", "cap", "alpha"]
    for kk, rr in a.group(b, keys).items():
        assert len(rr) == 16
        row = dict(zip(keys, kk))
        for k in ("within", "feasible", "includes", "positive", "ambiguous"):
            row[k] = sum(int(r[k]) for r in rr)
        for k in ("err", "gap", "lower", "upper"):
            vals = [float(r[k]) for r in rr if r[k] != ""]
            row[k] = np.mean(vals) if vals else ""
        out["bounds"].append(row)
    out["mixed_pairs"] = []
    for method in ["nativefix", "replay", "zero"]:
        vals = []
        for key, rr in a.group([x for x in m if x["group"] == "all"], ["seed"]).items():
            score = lambda k: np.mean(
                [float(r["relative"]) for r in rr if r["method"] == k]
            )
            vals.append(score("shift") - (score(method) if method != "zero" else 1.0))
        arr = np.array(vals)
        lo, hi = np.quantile(arr[ix].mean(1), [0.025, 0.975])
        out["mixed_pairs"].append(
            dict(
                comparator=method,
                mean=arr.mean(),
                lo=lo,
                hi=hi,
                wins=int((arr < 0).sum()),
            )
        )
    out["ablation"] = []
    for (k, met), rows in a.group(
        [r for r in read(contact) if r["regime"] == "joint"], ["width", "method"]
    ).items():
        item = dict(width=k, method=met)
        for name, fun in [
            ("original", lambda r: r),
            ("project", project),
            ("oracle", lambda r: project(r, True)),
        ]:
            item[name] = sum(
                all(a.gate(fun(r), 1) for r in rr)
                for rr in a.group(rows, ["seed"]).values()
            )
        item.update(
            tangent_sq=np.mean([float(r["tangent"]) ** 2 for r in rows]),
            mixed_sq=np.mean(
                [
                    (float(r["interaction"]) * float(r["inter_scale"]) / 4) ** 2
                    for r in rows
                ]
            ),
            max_interaction=max(float(r["interaction"]) for r in rows),
        )
        out["ablation"].append(item)
    return out


if __name__ == "__main__":
    import sys

    a.save(Path(sys.argv[1]), summaries(Path("follow_data"), Path("data/contact.csv")))

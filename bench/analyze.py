"""Table generator. All uncertainty uses intact training blocks. No scipy dependency."""

import history, csv, math, argparse
from pathlib import Path
import numpy as np
from collections import defaultdict

IX = np.random.default_rng(861).integers(20, size=(10000, 20))


def interval(x):
    x = np.asarray(x)
    assert x.shape == (20,) and np.isfinite(x).all()
    return tuple(map(float, [np.mean(x), *np.quantile(x[IX].mean(1), [0.025, 0.975])]))


def sign(x):
    wins = int((x < 0).sum())
    n = int((x != 0).sum())
    return (
        wins,
        n,
        min(
            1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, n - wins) + 1)) / 2**n
        ),
    )


def read(path, n, base):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 * n, (path, len(rows))
    assert sorted(set(int(r["seed"]) for r in rows)) == list(range(base, base + 20))
    return rows


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(g.items()))


def gate(r, factor):
    return (
        max(float(r[k]) for k in ("parent_n", "parent_t", "normal", "tangent"))
        <= 0.03 * factor
        and max(float(r[k]) for k in ("m_err", "f_err")) <= 0.30 * factor
        and float(r["couple"]) <= 0.50 * factor
    )


def aggregate(rows, keys, metrics, contact=False):
    results = []
    for key, rr in group(rows, keys).items():
        g = list(group(rr, ["seed"]).values())
        assert len(g) == 20 and all(len(x) == (2 if contact else 1) for x in g)
        if contact:
            assert all({r["direction"] for r in x} == {"0", "1"} for x in g)
        row = dict(zip(keys, key))
        for m in metrics:
            if rr[0][m] == "":
                assert all(r[m] == "" for r in rr)
                continue
            vals = [np.mean([float(r[m]) for r in x]) for x in g]
            row[m], row[m + "_lo"], row[m + "_hi"] = interval(vals)
        if contact and row["regime"] != "common":
            for name, factor in [("strict", 0.5), ("pass", 1), ("loose", 1.5)]:
                row[name] = sum(all(gate(r, factor) for r in block) for block in g)
        results.append(row)
    return results


def get(rows, m, **conditions):
    rr = [r for r in rows if all(r[k] == str(v) for k, v in conditions.items())]
    vals = [np.mean([float(r[m]) for r in x]) for x in group(rr, ["seed"]).values()]
    assert len(vals) == 20
    return np.array(vals)


def analyze(root):
    h = read(root / "history.csv", 28, 2000)
    b = read(root / "budget.csv", 28, 2000)
    c = read(root / "contact.csv", 3 * 3 * 2 * 15, 3000)
    w = read(root / "wires.csv", 98, 4000)
    hm = ["ratio", "mse", "floor", "gain", "effect_err", "nuisance", "tangent_mse"]
    cm = [
        "normal",
        "tangent",
        "base",
        "parent_n",
        "parent_t",
        "m_err",
        "f_err",
        "couple",
        "interaction",
        "joint",
        "m_scale",
        "f_scale",
        "couple_scale",
        "inter_scale",
    ]
    out = {
        "history": aggregate(h, ["split", "method"], hm),
        "budget": aggregate(b, ["n", "method"], hm),
        "contact": aggregate(c, ["width", "regime", "method"], cm, True),
    }
    pairs = [
        ("A", h, "bridge", "wide_bias", "ratio", dict(split="fresh")),
        ("B", b, "bridge", "wide_bias", "ratio", dict(n=32)),
        ("C", c, "shift", "nativefix", "tangent", dict(regime="joint", width=16)),
        ("D", c, "replay", "ridge", "tangent", dict(regime="joint", width=0)),
    ]
    tests = []
    for label, data, a, z, m, cond in pairs:
        diff = get(data, m, method=a, **cond) - get(data, m, method=z, **cond)
        mean, lo, hi = interval(diff)
        wins, n, p = sign(diff)
        tests.append(
            dict(
                test=label,
                a=a,
                b=z,
                metric=m,
                delta=mean,
                lo=lo,
                hi=hi,
                wins=wins,
                non_tied=n,
                p=p,
            )
        )
    prev = 0
    for j, t in enumerate(sorted(tests, key=lambda x: x["p"])):
        prev = t["holm"] = min(1, max(prev, t["p"] * (4 - j)))
    out["contrasts"] = tests
    out["information"] = [
        dict(split=k[0], seed=k[1], ok=int(history.passes(x)))
        for k, x in group(h, ["split", "seed"]).items()
    ]
    counts = ["tp", "tn", "fp", "fn", "abstain"]
    assert all(sum(int(r[k]) for k in counts) == 1 for r in w)
    out["wires"] = []
    for (m,), v in group(w, ["method"]).items():
        assert len(group(v, ["graph", "seed"])) == len(v) == 140
        out["wires"].append(
            dict(method=m, **{k: sum(int(r[k]) for r in v) for k in counts})
        )
    return out


def save(root, out):
    root.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(root / (name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    out = analyze(args.input)
    save(args.output, out)
    print(*out["contrasts"], sep="\n")
    for k, v in group(out["information"], ["split"]).items():
        print(k, sum(a["ok"] for a in v))

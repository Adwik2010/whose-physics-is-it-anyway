"""Generate the manuscript table bodies from the released records, or check them in place."""

from pathlib import Path
import csv
import math
import argparse
from statistics import mean

root = Path(__file__).resolve().parent
dest = root / "paper" / "tables"


def read(f):
    with (root / "bench" / (f + ".csv")).open(newline="") as h:
        return list(csv.DictReader(h))


def pick(data, **kw):
    return [r for r in data if all(r[k] == str(v) for k, v in kw.items())]


def one(data, **kw):
    (row,) = pick(data, **kw)
    return row


def num(data, k):
    return sum(int(r[k]) for r in data)


def f(x, n=3):
    return f"{float(x):.{n}f}"


def emit(name, rows, check):
    contents = "".join(
        (r if isinstance(r, str) else " & ".join(map(str, r)) + r" \\") + "\n"
        for r in rows
    )
    p = dest / (name + ".tex")
    if check:
        if p.read_text() != contents:
            raise ValueError("Table differs: " + name)
    else:
        dest.mkdir(exist_ok=True)
        p.write_text(contents, encoding="ascii")


def initial():
    x = read("audit_data/input")
    p = read("audit_data/predictions")
    k = read("audit_data/key")
    assert len(x) == len(p) == len(k) == 216
    for case, name in [
        ("natural", "Natural"),
        ("clean", "Clean exchange"),
        ("leak", "Leaky exchange"),
    ]:
        ns = []
        for r in pick(k, case=case):
            i = one(x, id=r["id"])
            h = one(p, id=r["id"])
            a = float(r["truth"])
            sep = (a - float(h["cap"])) * math.sqrt(float(i["xx"])) > 2 * float(
                h["tol"]
            )
            ns.append(dict(h, truth=a, sep=sep, ae=abs(float(h["point"]) - a)))
        pos = [r for r in ns if r["truth"] > 0]
        null = [r for r in ns if r["truth"] == 0]
        assert (len(pos), len(null)) == (60, 12)
        assert not num(null, "positive")
        yield [
            name,
            f(mean(r["ae"] for r in pos), 4),
            num(pos, "positive"),
            num(pos, "sep"),
            60 - num(pos, "feasible"),
            12 - num(null, "feasible"),
        ]


def sensitivity(a):
    for sp, name in [("normal", "In range"), ("fast", "Faster")]:
        if sp == "fast":
            yield r"\midrule"
        for m in [0.0, 0.002, 0.005, 0.01]:
            t = [
                r
                for r in pick(a, speed=sp, padding=m)
                if r["mode"] in ("natural", "constant", "clean")
            ]
            assert len(t) == 270 and not num(pick(t, weight=0.0), "positive")
            seeds = {r["seed"] for r in t}
            assert len(seeds) == 18
            lows = [num(pick(t, seed=i), "contains") for i in seeds]
            assert sum(lows) == num(t, "contains")
            yield [
                name,
                f(m),
                sum(lows),
                min(lows),
                270 - num(t, "feasible"),
                sum(float(r["rms"]) > float(r["budget"]) for r in t),
                num(t, "positive"),
            ]


def shifts():
    a = read("follow_data/mixed")
    for d, tag in [(0, r"\(0\to1\)"), (1, r"\(1\to0\)")]:
        if d:
            yield r"\midrule"
        for group in ("all", "sliding", "transition", "stuck"):
            t = pick(a, method="shift", direction=d, group=group)
            assert len(t) == 16
            yield [tag, group.capitalize(), f"{num(t, 'n'):,}"] + [
                f(mean(float(r[k]) for r in t), n) if t[0][k] else "--"
                for k, n in [
                    ("tangent", 4),
                    ("scale", 4),
                    ("error", 4),
                    ("relative", 3),
                    ("slope", 3),
                ]
            ]


def contacts():
    a = read("tables/contact")
    b = read("follow_tables/ablation")
    for w, cut, methods in [
        (1, "Scalar", ["ridge"]),
        (16, "Wide", ["ridge", "nativefix", "shift", "replay"]),
        (0, "Flat", ["ridge", "shift", "replay"]),
    ]:
        for m in methods:
            r = one(a, regime="joint", width=w, method=m)
            proj = one(b, width=w, method=m)
            assert proj["original"] == r["pass"]
            yield (
                [
                    cut,
                    {
                        "replay": "Output replay",
                        "shift": "Shift",
                        "ridge": "Ridge",
                        "nativefix": "Correct",
                    }[m],
                ]
                + [
                    f(r[k], n)
                    for k, n in [
                        ("normal", 4),
                        ("tangent", 4),
                        ("couple", 3),
                        ("interaction", 3),
                    ]
                ]
                + [r["pass"], proj["project"]]
            )


def history():
    a = read("tables/budget")
    b = read("tables/history")
    for m, name in [
        ("bridge", "Trained, 12"),
        ("random", "Random, 12"),
        ("bias12", "Random + bias, 12"),
        ("wide_random", "Random, 128"),
        ("wide_bias", "Random + bias, 128"),
    ]:
        yield (
            [name]
            + [f(one(a, method=m, n=n)["ratio"], 4) for n in (32, 128, 512, 4096)]
            + [
                f(one(b, split="fresh", method=m)["ratio"], 4)
                if m != "bias12"
                else "--"
            ]
        )


def balls():
    a = read("measured/by_ball")
    b = read("measured/measured")
    methods = ["bridge", "no_history", "adjusted_bridge", "other_ols"]
    ids = sorted({r["ball"] for r in a})
    assert len(ids) == 9
    for ball in ids:
        yield (
            [ball.split("_")[0]]
            + [f"{float(one(a, method=m, ball=ball)['bias']):+.3f}" for m in methods]
            + [f"{float(one(a, method='bridge', ball=ball)['mse_delta']):+.3f}"]
        )
    yield r"\midrule"
    yield ["RMSE"] + [f(one(b, method=m)["rmse"]) for m in methods] + ["--"]


def decoders(a):
    for j in range(6):
        t = pick(a, padding=0.002, split=j)
        seeds = sorted({r["seed"] for r in t})
        assert len(seeds) == 3
        row = [j, f(pick(t, mode="clean")[0]["cap"], 2), f(t[0]["budget"], 5)]
        for speed in ["normal", "fast"]:
            for seed in seeds:
                u = [
                    r
                    for r in pick(t, speed=speed, seed=seed)
                    if r["mode"] in ("natural", "constant", "clean")
                ]
                assert len(u) == 15
                row.append(num(u, "contains"))
        yield row


def departures(a):
    for mode, tag in [
        ("varying", "Varying fraction"),
        ("increment", "Increment"),
        ("gate", "Nonlinear gate"),
    ]:
        row = [tag]
        for sp in ["normal", "fast"]:
            t = [
                r
                for r in pick(a, padding=0.002, speed=sp, mode=mode)
                if r["weight"] != "1.0"
            ]
            assert len(t) == (18 if mode == "gate" else 72)
            row += [len(t), num(t, "feasible"), num(t, "positive")]
        yield row


def main(check):
    a = read("repeats/cases")
    assert len(a) == 3744 and len(read("repeats/checks")) == 372
    for func in [initial, history, contacts, shifts, balls]:
        emit(func.__name__, func(), check)
    for func in [sensitivity, departures, decoders]:
        emit(func.__name__, func(a), check)
    print("Checked" if check else "Wrote", "eight table bodies.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)

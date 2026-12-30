"""Post-review audits of reported results, no new training. Run in the benchmark folder."""

import csv, math, collections, tempfile
from pathlib import Path
import estimate_locked as estimate
from statistics import mean


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def main():
    root = Path("audit_data")
    x, k, p = [read(root / (f + ".csv")) for f in ["input", "key", "predictions"]]
    assert len(k) == len(x) == len(p) == 216
    cap, tol = estimate.calibrate(root / "calibrate.csv")
    print(
        "Independent write experiments with an insufficient cap under the simulator",
        0.96**32,
    )
    print(
        "Repeated rr values",
        sum(v > 1 for v in collections.Counter(a["rr"] for a in x).values()),
    )
    print("Unique candidate gap second moments", len(set(a["xx"] for a in x)))
    slots = {}
    with tempfile.TemporaryDirectory() as d:
        for obs, key, pred in zip(x, k, p):
            assert obs["id"] == key["id"] == pred["id"]
            inp = Path(d) / "i.csv"
            out = Path(d) / "o.csv"
            with inp.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(obs))
                w.writeheader()
                w.writerow(obs)
            estimate.predict(inp, root / "calibrate.csv", out)
            assert read(out) == [pred]
            if float(key["truth"]) > 0:
                slots[key["seed"], key["rep"], key["case"]] = (
                    float(key["truth"]),
                    int(pred["positive"]),
                    math.sqrt(float(obs["xx"])),
                    float(pred["cap"]),
                    int(pred["feasible"]),
                )
    print("All rows match one-at-a-time predictions.")
    seeds = sorted(set(s for s, i, t in slots))
    for mode in ["natural", "clean", "leak"]:
        rec = [r for (seed, i, m), r in slots.items() if m == mode]
        print(mode, "by true weight")
        for a, b in [(0, 0.25), (0.25, 0.35), (0.35, 1)]:
            rr = [p for z, p, _, _, _ in rec if a < z <= b]
            print((a, b), sum(rr), len(rr))
        print(
            "guarantee at common cap",
            sum((z - c) * g > 2 * tol for z, p, g, c, v in rec),
            "of",
            len(rec),
        )
    changes = []
    for s in seeds:
        changes.append(
            [
                slots[s, str(i), "clean"][1] - slots[s, str(i), "natural"][1]
                for i in range(1, 6)
            ]
        )
    print(
        "gained and lost positive calls",
        sum(t == 1 for d in changes for t in d),
        sum(t == -1 for d in changes for t in d),
    )
    print("within-block net changes", list(map(sum, changes)))
    rows = read("follow_data/mixed.csv")
    for i in ["0", "1"]:
        rr = [
            r
            for r in rows
            if r["method"] == "shift"
            and r["group"] == "transition"
            and r["direction"] == i
        ]
        print(
            "direction",
            i,
            "transition error and slope",
            mean(float(r["relative"]) for r in rr),
            mean(float(r["slope"]) for r in rr),
        )


if __name__ == "__main__":
    main()

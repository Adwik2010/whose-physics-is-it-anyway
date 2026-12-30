"""Evaluate locked predictions and retrospective leakage sensitivity. No retraining here."""

from pathlib import Path
import csv
import analyze
import numpy as np
import follow

IX = np.random.default_rng(861).integers(16, size=(10000, 16))


def point_summary(rows):
    assert len(rows) == 16 * 32
    out = []
    for (reg, case), g in analyze.group(rows, ["regime", "case"]).items():
        base = [
            r
            for r in rows
            if r["case"] == "natural" and r["regime"] == reg and r["kind"] == "uniform"
        ]
        cont = [r for r in g if r["kind"] == "uniform"]
        assert [r["seed"] for r in base] == [r["seed"] for r in cont]
        menu = [r for r in g if r["kind"] == "menu"]
        e = np.array([float(r["error"]) for r in cont])
        diff = e - np.array([float(r["error"]) for r in base])
        lo, hi = np.quantile(diff[IX].mean(1), [0.025, 0.975])
        assert len(cont) == 16 and len(menu) == 48
        out.append(
            dict(
                regime=reg,
                case=case,
                hits=sum(int(r["correct"]) for r in menu),
                perfect=sum(
                    all(int(r["correct"]) for r in b)
                    for b in analyze.group(menu, ["seed"]).values()
                ),
                midpoint=sum(int(r["midpoint_possible"]) for r in cont),
                mae=e.mean(),
                delta=diff.mean(),
                lo=lo,
                hi=hi,
            )
        )
    return out


def tipping(rows):
    out = []
    for kind in ["clean", "leaky"]:
        r = [
            a
            for a in rows
            if a["regime"] == "joint"
            and a["kind"] == kind
            and a["read"] == "final"
            and float(a["tol"]) == 0.02
            and float(a["cap"]) == 0
            and float(a["alpha"]) == 0.25
        ]
        assert len(r) == 16
        v = np.array([float(a["lower"]) for a in r])
        for cap in [0, 0.10, 0.15, 0.175, 0.20, 0.25, 0.3, 0.4]:
            out.append(
                dict(
                    case=kind,
                    cap=cap,
                    positive=int((v > cap + 1.0e-10).sum()),
                    min_lower=v.min(),
                    max_lower=v.max(),
                )
            )
    return out


def evaluate(k, p):
    key = {r["id"]: r for r in k}
    preds = {r["id"]: r for r in p}
    assert key.keys() == preds.keys() and len(k) == len(p) == len(key) == 216
    combined = []
    for idx, r in key.items():
        z = preds[idx]
        truth = float(r["truth"])
        bad = int(float(r["error"]) > float(z["tol"]))
        leak = int(float(r["leak"]) > float(z["cap"]) + 1e-12)
        feas = int(z["feasible"])
        excluded = int(
            feas and not (float(z["lo"]) - 1e-10 <= truth <= float(z["hi"]) + 1e-10)
        )
        width = float(z["hi"]) - float(z["lo"]) if feas else 0.0
        if not bad and not leak:
            assert feas and not excluded
        combined.append(
            dict(
                seed=r["seed"],
                case=r["case"],
                group="zero" if truth == 0 else "positive",
                n=1,
                feasible=feas,
                excluded=excluded,
                viol_error=bad,
                viol_leak=leak,
                positive=int(z["positive"]),
                mae=abs(truth - float(z["point"])),
                width=width,
            )
        )

    def summarize(keys):
        out = []
        for k, g in analyze.group(combined, keys).items():
            row = dict(zip(keys, k))
            for field in [
                "n",
                "feasible",
                "excluded",
                "viol_error",
                "viol_leak",
                "positive",
            ]:
                row[field] = sum(r[field] for r in g)
            row["mae"] = np.mean([r["mae"] for r in g])
            row["width"] = (
                sum(r["width"] for r in g) / row["feasible"] if row["feasible"] else ""
            )
            row["incompatible"] = row["n"] - row["feasible"]
            row["covered"] = row["feasible"] - row["excluded"]
            out.append(row)
        return out

    return summarize(["case", "group"]), summarize(["seed", "case", "group"])


def tables(path, integrated):
    r = lambda name: follow.read(path / (name + ".csv"))
    out = {
        "estimates": point_summary(r("points")),
        "tipping": tipping(follow.read(integrated)),
    }
    out["challenge"], out["by_seed"] = evaluate(r("key"), r("predictions"))
    return out


if __name__ == "__main__":
    import sys

    analyze.save(
        Path(sys.argv[1]),
        tables(Path("audit_data"), Path("follow_data/identification.csv")),
    )

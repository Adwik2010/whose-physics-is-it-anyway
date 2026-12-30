"""Compare the locked endpoint predictions with the subsequently joined key."""

import csv
from pathlib import Path
import analyze
from follow import read
from statistics import mean


def score(root):
    truth = read(root / "truth.csv")
    p = read(root / "locked.csv")
    assert len(p) == len(truth) == 288
    lookup = {r["id"]: r for r in p}
    assert len(lookup) == 288
    out = []
    for r in truth:
        z = lookup[r["id"]]
        feas = int(z["feasible"])
        a = float(r["truth"])
        exc = int(feas and not (float(z["lo"]) - 1e-10 <= a <= float(z["hi"]) + 1e-10))
        err = int(float(r["error"]) > float(z["tol"]))
        if not err:
            assert not exc and feas
        out.append(
            dict(
                seed=r["seed"],
                case=r["case"],
                weight=a,
                positive=int(z["positive"]),
                incompatible=1 - feas,
                violated=err,
                excluded=exc,
                width=float(z["hi"]) - float(z["lo"]) if feas else "",
            )
        )

    def by(fields):
        vals = []
        for key, g in analyze.group(out, fields).items():
            r = dict(zip(fields, key))
            r["n"] = len(g)
            for k in ["positive", "incompatible", "violated", "excluded"]:
                r[k] = sum(i[k] for i in g)
            widths = [i["width"] for i in g if i["width"] != ""]
            r["width"] = mean(widths) if widths else ""
            vals.append(r)
        return vals

    return dict(boundary=by(["case", "weight"]), models=by(["case", "seed"]))


if __name__ == "__main__":
    import sys

    analyze.save(Path(sys.argv[1]), score(Path("boundary_data")))

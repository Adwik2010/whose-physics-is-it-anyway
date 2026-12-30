"""Reproduce with Python 3.12 and numpy 2.2.6. No downloads or privileged services."""

import argparse, subprocess, sys, csv, math, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import analyze, follow, audit_summary, boundary_scores, estimate_locked as estimate

HOME = Path(__file__).resolve().parent


def collect(tmp, data):
    data.mkdir(parents=True, exist_ok=True)
    for key, path in [("history", "b_history"), ("budget", "b_budget"), ("wires", "w")]:
        shutil.copyfile(tmp / (path + ".csv"), data / (key + ".csv"))
    with (data / "contact.csv").open("wb") as f:
        for i in range(2):
            with (tmp / f"c{i}.csv").open("rb") as s:
                line = s.readline()
                if not i:
                    f.write(line)
                shutil.copyfileobj(s, f)
    analyze.save(data.parent / "tables", analyze.analyze(data))


def compare(p, q):
    with p.open(newline="") as a, q.open(newline="") as b:
        aa, bb = list(csv.reader(a)), list(csv.reader(b))
        assert len(aa) == len(bb), (p, len(aa), len(bb))
        mx = 0.0
        for i, (x, y) in enumerate(zip(aa, bb)):
            assert len(x) == len(y), (p, i)
            for j, (s, t) in enumerate(zip(x, y)):
                if s == t:
                    continue
                try:
                    r = abs(float(s) - float(t))
                except ValueError:
                    raise AssertionError((p, i, j, s, t))
                assert math.isfinite(r) and r < 1e-7, (p, i, j, s, t)
                mx = max(mx, r)
        print(p.name, len(aa) - 1, "max abs", mx)


def audit(out, jobs, execute):
    d = out / "audit_data"
    d.mkdir()
    todo = [
        ["point.py", "--start", "6500", "--n", "16", "--out", str(d / "points.csv")],
        ["challenge.py", str(d), "--calibrate"],
        ["challenge.py", str(d)],
    ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(execute, todo))
    estimate.predict(d / "input.csv", d / "calibrate.csv", d / "predictions.csv")
    analyze.save(
        out / "audit_tables",
        audit_summary.tables(d, HOME / "follow_data" / "identification.csv"),
    )
    for key in ("audit_data", "audit_tables"):
        for p in (HOME / key).glob("*.csv"):
            compare(p, out / key / p.name)


def boundary_check(out, execute, quick):
    d = HOME / "boundary_data" if quick else out / "boundary_data"
    if not quick:
        execute(["boundary.py", str(d)])
        estimate.predict(
            d / "probes.csv", HOME / "audit_data" / "calibrate.csv", d / "locked.csv"
        )
        for p in (HOME / "boundary_data").glob("*.csv"):
            compare(p, d / p.name)
    analyze.save(out / "boundary_tables", boundary_scores.score(d))
    for p in (HOME / "boundary_tables").glob("*.csv"):
        compare(p, out / "boundary_tables" / p.name)


def run(out, jobs, quick, audit_only, boundary_only):
    out.mkdir(exist_ok=False, parents=True)

    def execute(cmd):
        subprocess.run([sys.executable, "-B", *cmd], check=True, cwd=HOME)

    execute(["-m", "unittest", "discover"])
    if boundary_only:
        boundary_check(out, execute, False)
        print("PASS boundary retraining")
        return
    if audit_only:
        audit(out, jobs, execute)
        print("PASS supplemental retraining")
        return
    if quick:
        analyze.save(out / "tables", analyze.analyze(HOME / "data"))
        analyze.save(
            out / "follow_tables",
            follow.summaries(HOME / "follow_data", HOME / "data" / "contact.csv"),
        )
        analyze.save(
            out / "audit_tables",
            audit_summary.tables(
                HOME / "audit_data", HOME / "follow_data" / "identification.csv"
            ),
        )
        for p in (HOME / "audit_tables").glob("*.csv"):
            compare(p, out / "audit_tables" / p.name)
    else:
        todo = [
            [
                "contact.py",
                "--start",
                str(3000 + 10 * i),
                "--n",
                "10",
                "--out",
                str(out / f"c{i}.csv"),
            ]
            for i in (0, 1)
        ]
        todo += [
            ["budget.py", "--start", "2000", "--n", "20", "--out", str(out / "b")],
            ["wires.py", "--start", "4000", "--n", "20", "--out", str(out / "w.csv")],
        ]
        todo += [
            [
                "integrated.py",
                "--start",
                str(6000 + 8 * i),
                "--n",
                "8",
                "--out",
                str(out / f"i{i}"),
            ]
            for i in (0, 1)
        ]
        todo += [
            [
                "mixed.py",
                "--start",
                str(6200 + 8 * i),
                "--n",
                "8",
                "--out",
                str(out / f"m{i}.csv"),
            ]
            for i in (0, 1)
        ]
        todo += [["measured.py", str(out / "measured")]]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(execute, todo))
        collect(out, out / "data")
        follow.collect(out, out / "follow_data")
        analyze.save(
            out / "follow_tables",
            follow.summaries(out / "follow_data", out / "data" / "contact.csv"),
        )
        for key in ("data", "follow_data", "measured"):
            for p in (HOME / key).glob("*.csv"):
                compare(p, out / key / p.name)
        audit(out, jobs, execute)
    boundary_check(out, execute, quick)
    for key in ("tables", "follow_tables"):
        for p in (HOME / key).glob("*.csv"):
            compare(p, out / key / p.name)
    print("PASS", "tables only" if quick else "retraining and tables")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("new_directory", type=Path)
    p.add_argument("--jobs", type=int, choices=[1, 2, 3], default=2)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true")
    g.add_argument("--audit-only", action="store_true")
    g.add_argument("--boundary-only", action="store_true")
    a = p.parse_args()
    run(a.new_directory.resolve(), a.jobs, a.quick, a.audit_only, a.boundary_only)

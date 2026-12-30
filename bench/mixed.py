"""Follow-up test at width 16. Separate the mixed component from main effects."""

import contact as c
import numpy as np
import csv, argparse


def delta(y):
    return (y[1, 1] - y[0, 1] - y[1, 0] + y[0, 0])[:, 1]


def experiment(seed):
    k = 16
    nets = [c.train(seed, k, i) for i in range(2)]
    for i in range(2):
        a, b = nets[:: 1 if not i else -1]
        rng = np.random.default_rng([seed, 610])
        bank = c.states(rng, 2048, "common")
        maps = {"ridge": c.bridge(a, b, k, bank)}
        fit = c.fitlift(b, k, bank)
        s = c.states(rng, 2048, "joint")
        u, t, m, w, v = s
        pred = {}
        for l in (0, 1):
            for j in (0, 1):
                p = c.predict(a, b, k, maps, fit, s, l, j)
                xx = (u, t, (l + 1) * m, (j + 1) * w, v)
                p["truth"] = c.truth(xx, i, 1 - i)
                p["own"] = c.truth(xx, 1 - i, 1 - i)
                p["native"] = c.run(b, k, *c.encode(xx))
                for name in [
                    "truth",
                    "native",
                    "own",
                    "shift",
                    "nativefix",
                    "replay",
                    "ridge",
                    "lift",
                ]:
                    pred.setdefault(name, []).append(p[name])
        data = {
            key: np.array(vals).reshape(2, 2, len(u), 2) for key, vals in pred.items()
        }
        y = data.pop("truth")
        own = data.pop("own")
        for key, yp in data.items():
            target = own if key == "native" else y
            sliding = target[..., 1] != 0
            all_slide = sliding.all((0, 1))
            any_slide = sliding.any((0, 1))
            truth = delta(target)
            est = delta(yp)
            for group, mask in [
                ("all", np.ones(len(u), bool)),
                ("sliding", all_slide),
                ("transition", any_slide & ~all_slide),
                ("stuck", ~any_slide),
            ]:
                z = truth[mask]
                p = est[mask]
                assert len(p) > 0
                vals = dict(
                    seed=seed,
                    direction=i,
                    method=key,
                    group=group,
                    n=len(p),
                    tangent=c.rms((yp - target)[:, :, mask, 1]),
                    scale=c.rms(z),
                    error=c.rms(p - z),
                )
                if group != "stuck":
                    vals.update(
                        slope=(z @ p) / (z @ z), relative=c.rms(p - z) / c.rms(z)
                    )
                yield vals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.out, "x", newline="") as f:
        for i in range(a.n):
            rows = list(experiment(a.start + i))
            if not i:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
            wr.writerows(rows)
            f.flush()
            print(a.start + i, flush=True)

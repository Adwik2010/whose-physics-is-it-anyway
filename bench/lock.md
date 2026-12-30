# Blind prediction lock

Predictions were hashed on 2026-12-29 at 10:01:06 UTC according to the host clock. This is a local integrity record. An independent timestamping service was not used.

## Inputs and protections

The estimator matched its previously frozen SHA-256 before execution. This run stayed in the blind directory. The estimator read only input.csv (id, mode, xx, xr, rr) and calibrate.csv (kind, value). No labels or scoring results were accessed. No fitting choices changed after the freeze.

The command was `python -B estimate.py input.csv calibrate.csv predictions.csv`. The independent calibration records comprised 32 write fractions and 30 decoder RMS errors. Applying the fixed rules gave a write cap of 0.25, a natural cap of 0 and a common RMS tolerance of 0.01202340556260401.

The prediction digest was saved in `predictions.sha256` before inspecting aggregate prediction counts. All 216 input IDs were unique and matched the output IDs in order. Incompatible cases have blank bounds and a zero positive flag. Counts describe predictions only.

| Mode | Cases | Feasible with positive lower bound* | Other feasible | Incompatible |
| --- | ---: | ---: | ---: | ---: |
| Natural | 72 | 20 | 46 | 6 |
| Write | 144 | 101 | 42 | 1 |
| Total | 216 | 121 | 88 | 7 |

*The positive flag requires a lower bound greater than 1e-10.

## File digests

SHA-256 hashes are for the exact file bytes, including line endings.

```
90c569973b7ac546cca01de4782e638d9a23c2ab1ddd943971af73fcbe6884f8  estimate.py
2ef5ee0d1010ea73afe278ad14247b3b07733a3343fafae7f317425ed9dd17ec  input.csv
5b2d522a0ac15a1307abcd94ce73020bacb6f6092804ec33286f4a734e50bb69  calibrate.csv
3c0b21c22e8e338b4a95b0f704efe1b42dbec5cbabbaf13a372763dac08b0167  predictions.csv
```

## Publication note

The estimator hash above records the original script. After formatting and comment cleanup the equivalent historical scorer is `estimate_locked.py` (SHA-256 `6fb184f21bb053982b1261fd2735ca47df8b06d27ee1323459489d900e4c6a19`). The supplied input and prediction CSVs keep their original bytes. Calibration is in `audit_data/calibrate.csv`. The public `estimate.py` includes the numerical boundary correction described in [README.md](README.md).

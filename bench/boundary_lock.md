# Blinded prediction lock

Run started on 2026-12-29 at 10:09:37 UTC in a separate working directory with Python 3.12.10. The scorer reviewed the supplied estimator and checked its SHA-256 against the expected value before execution. The estimator ran once without edits or tuning and exited successfully. The scorer did not access outcome labels or adjacent project files.

```powershell
python -B estimate.py probes.csv calibrate.csv locked.csv
```

## Inputs and calibration

The probe file contained 288 rows with fields `id,mode,xx,xr,rr`. Of these, 216 used write mode and 72 used natural mode. The calibration file contained 62 rows with fields `kind,value`.

- The maximum of the 32 write values was 0.2473385203006899. The estimator rounded this up to a cap of 0.25. The natural mode cap was 0.
- The maximum of the 30 decoder values was 0.01002340556260401. Adding the fixed 0.002 margin gave a tolerance of 0.01202340556260401 for both modes.

The output contained 288 predictions. All 288 unique IDs matched the input in order. Row counts exclude headers.

## SHA-256 checksums

The estimator and input hashes were unchanged after scoring.

| File | SHA-256 |
| --- | --- |
| `estimate.py` | `90C569973B7AC546CCA01DE4782E638D9A23C2AB1DDD943971AF73FCBE6884F8` |
| `probes.csv` | `2733D9C655CC5D0C7434F962D9E024A44AD3EB22863C00309C30249F47146921` |
| `calibrate.csv` | `5B2D522A0AC15A1307ABCD94CE73020BACB6F6092804EC33286F4A734E50BB69` |
| `locked.csv` | `D2B4125A338E8A012FE40429D0BE33D083699DBE3657600A5E17D41A821660C6` |

## Publication note

The estimator hash above records the original script. After formatting and comment cleanup the equivalent historical scorer is `estimate_locked.py` (SHA-256 `6fb184f21bb053982b1261fd2735ca47df8b06d27ee1323459489d900e4c6a19`). The supplied input and prediction CSVs keep their original bytes. Calibration is in `audit_data/calibrate.csv`. The public `estimate.py` includes the numerical boundary correction described in [README.md](README.md).

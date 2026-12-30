# Rebound benchmark

All experiments use Python 3.12 and NumPy 2.2.6. The supplied files were generated on Windows x64 with one BLAS thread per process. Numerical differences can accumulate with other processors or BLAS kernels. No pretrained weights, online services or GPU are needed. Run from this directory with a fresh destination for each command.

| Command | What it checks |
| --- | --- |
| `python -B -m unittest discover` | Model derivatives, interventions, regression, numerical boundaries and the 504 saved decisions |
| `python -B reproduce.py ../quick --quick` | Tests and summary tables from supplied records |
| `python -B reproduce.py ../full --jobs 3` | Refit the original models and compare all 35 generated CSVs, including measured outcomes |
| `python -B repeat.py ../fresh --jobs 2` | Refit all six calibration splits and the corresponding held-out models |
| `python -B check_repeats.py ../fresh` | Compare the new records with the two files in [repeats](repeats/) and check the assumptions and counts |
| `python -B postcheck.py` | Inspect the original near-threshold and pairing checks |

Do not enable Python's `-O` flag. The reproduction program uses assertions for comparisons, checks row order, requires matching categories and flags, and accepts absolute numerical differences below 1e-7. It refuses to overwrite an existing run. Smaller reruns of the original experiments use `--audit-only` or `--boundary-only` in place of `--quick`. See the [project guide](../README.md) to generate the paper tables from these files.

## Which outputs go with which experiment?

| Question | Protocol and implementation | Records |
| --- | --- | --- |
| Does history reach a frozen predictor? | [History](history.md), [paired budgets](budget.py), [original comparisons](protocol.md) | [Original models](data/), [summaries](tables/) |
| Do exchanged responses influence friction? | [Contact](contact.md), [interaction audit](mixed.md), [integrated study](integrated.md) | [Raw follow-ups](follow_data/), [summaries](follow_tables/) |
| Do interventions isolate a candidate? | [Seven circuits](wires.md), [bounds](bounds.md), [exact separation](limits.md) | [Wiring counts](tables/wires.csv) |
| Can a point estimator beat a worst-case guarantee? | [Point protocol](point.md), [label-withheld test](blind.md), [prediction record](lock.md) | [Audit inputs and key](audit_data/), [summaries](audit_tables/) |
| What happens at the cap? | [Boundary test](threshold.md), [prediction record](boundary_lock.md) | [Boundary inputs and key](boundary_data/), [summaries](boundary_tables/) |
| Does calibration transfer across decoders? | [Follow-up plan](recalibration.md), [generator](repeat.py) | [372 calibration rows](repeats/checks.csv), [3,744 scored rows](repeats/cases.csv) |
| Does history help on measured impacts? | [Protocol](measured.md), [data audit](source.md), [extraction](extract_sliotar.py) | [Input](sliotar.csv), [individual errors](measured/by_ball.csv) |

Rows within a model share training. Repeated weights, readouts, directions, speed ranges and padding values are paired conditions. Methods with different access to inputs, responses or calibration data answer different questions.

## Estimate a conditional interval

```python
from integrated import identify

D = [0.7, 0.3]
L = [0.3, 0.7]
y = [0.5, 0.5]
interval = identify(D, L, y, tol=0.02, cap=0.25)
print(interval)
```

Supply the same shape and units for both observed candidate arrays and final normal speeds. The scalar weights and one-way value leakage must be constant across the array. The RMS error limit and cap are explicit assumptions. A return value of `None` indicates incompatible data. A feasible interval containing zero cannot establish positive donor weight. If the assumptions are unjustified, abstain even if an interval can be computed. The separate three-wire diagnostic in [wires.py](wires.py) defaults to abstention without an isolation flag.

For aggregate moments, run `python -B estimate.py input.csv calibration.csv predictions.csv`. See [estimator.md](estimator.md) for the fields and [audit_data](audit_data/) for examples. The two calibration maxima are empirical. Use independent evidence to justify any new limits. The public solver checks feasibility on decimal representations using rational arithmetic, then computes the roots with 70-digit decimal precision. This cannot undo rounding before the input was supplied.

## Integrity and data credit

The original float solver can reject a singleton interval because of roundoff. It is retained as `estimate_locked.py` only for historical reproduction. The two prediction records name the original unformatted estimator. Comments and formatting changed for publication. The Python syntax trees were compared to the archived sources, and all original outputs were regenerated. Historical local records establish no independent timestamp or access restrictions. The 3,072 records in `follow_data/identification.csv` retain the original study's numerical tolerances. Use `integrated.identify` or `estimate.estimate` for new data.

The [adapted CSV](sliotar.csv) is based on Ian Kiernan's [2025 Zenodo dataset](https://doi.org/10.5281/zenodo.17192316), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extraction selected fields, formatted dates, separated units and computed rebound speeds. The original workbook is optional for reproduction.
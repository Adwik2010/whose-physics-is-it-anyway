# Measured impact data audit

**A limited test of cross-speed prediction is feasible.** The available measurements support a question about whether an earlier impact on a particular ball helps predict its response to a later launch. They contain no randomized paired assignments of material and friction, and no labels for which network component supplied an impulse. This audit checks measurement, grouping and timing. It does not evaluate predictive performance.

## Source and rights

Ian Kiernan (2025), [Dataset for High-Speed Impact Characterisation of the GAA Smart Sliotar](https://doi.org/10.5281/zenodo.17192316), Zenodo v1, 24 September 2025. The [Zenodo metadata](https://zenodo.org/api/records/17192316) and [DataCite registration](https://api.datacite.org/dois/10.5281/zenodo.17192316) both specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV adapts the original data by selecting columns, formatting dates, separating speed units and computing rebound speed. Keep this credit and the license link with any redistribution.

Kiernan, Kent, Moran and Brabazon (2026), [peer-reviewed article](https://doi.org/10.1177/17543371261491507), [open manuscript](https://doras.dcu.ie/33542/1/High-Speed-Impact-Characterisation-of-the-GAA-Smart-Sliotar-Final.pdf), Eq. 2 and sections 2.2 to 2.4, describe a fixed steel plate, a camera-based speed and restitution measurement and nine balls from nine manufacturers. Each ID represents one physical ball. A bare core and the corresponding full ball belong to the same group. Manufacturer and specimen effects are inseparable here. There is one surface for the high-speed apparatus.

## Reproduction and audit trail

Download [High Speed CoR Data.xlsx](https://zenodo.org/records/17192316/files/High%20Speed%20CoR%20Data.xlsx?download=1), 30,386 bytes. Its MD5 matches Zenodo's c1737340225a6a7ad20f79e6149a11f8 and its SHA-256 is 21c594780dc035bb872742ea61ff9bf46e4c1fc86576c8bbf82381a2c739dd0b. In this working directory the same input is called high.xlsx. Run the portable standard-library extractor with the file's original name as follows.

```
python extract_sliotar.py "High Speed CoR Data.xlsx" sliotar.csv
```

CSV SHA-256 is 1b3b7c06fc6db92c6a2eb179be04a62ebc362142d2f8519bd8fb92d4460e1e63 with UTF-8 and LF. The script verifies the original file digest, expected headers, unique trial records, group counts and within-ball date order. An independent round-trip check also matched all 264 rows and dates to the original. No author or workbook properties are exported.

| Field | Provenance |
|---|---|
| source_row | Original worksheet row 2 through 265, solely for audit. Row order does not indicate launch order. |
| ball | A, nine intact identifiers 401_1 through 409_1. |
| condition | Q, Full or Core. |
| nominal_mps | R, integer speed category stripped of m/s. |
| date | P, Excel 1900 system converted to ISO date. No within-day time. |
| impact_mps | B, measured incoming speed in m/s, distinct from category. |
| cor | D, dimensionless measured coefficient of restitution. |
| rebound_mps | B times D, reconstructed scalar rebound speed in m/s. The product inherits rounding and measurement errors in both columns. |

Only source_row and the six selected worksheet fields are needed to trace a measurement. All impact speeds and COR values round-trip at three decimals. Six decimal places in the product record arithmetic precision only. A query's own COR or reconstructed speed is an outcome. The table contains no independent measurement of a second normal speed, and the scalar is not a resolved tangential component.

## Counts and chronology

| Configuration | Nominal speed in m/s | Trials | Per ball |
|---|---:|---:|---|
| Full | 5 | 45 | 5 |
| Full | 10 | 45 | 5 |
| Full | 15 | 43 | 405_1 and 408_1 have 4 each, others 5 |
| Full | 20 | 45 | 5 |
| Full | 25 | 41 | 402_1 has 2 and 403_1 has 4, others 5 |
| Core | 15 | 45 | 5 |

There are 219 full-ball launches and 45 bare-core launches. The paper describes five valid repeats per condition. This workbook contains six fewer full-ball records than that description predicts. We retain all available records and do not infer why those entries are missing. Each row has a unique combination of the six extracted measurement fields. There is no separate event identifier apart from the worksheet row.

The 5 m/s full-ball series spans 4.741 to 5.991 m/s. Its 44 launches on April 22 and one on April 23, 2024 precede each corresponding ball's five 20 m/s launches. The latter span 18.131 to 20.478 m/s, with one on April 23 and 44 on April 25. The April 23 exceptions belong to different IDs, 404_1 at 5 and 406_1 at 20. The latest low-speed date is strictly earlier than the earliest 20 m/s date within each specimen. A cross-ball substitution can fall on the same day. Higher nominal speed generally cannot establish event order in this workbook. The data establish a later launch, with possible intervening collisions.

Nine groups underlie these measurements. Enumerating multiple diagnostic and target pairings creates repeated uses of the same launches. Specimen, manufacturing differences, speed, date and possible wear all limit interpretation. The paper discusses a speed dependence of restitution, so exact constancy of a hidden coefficient is unsupported. These observations cannot validate the synthetic twin bound, establish a unique causal pathway, or isolate a friction effect.

## Other sources checked

* [MIT MCube, planar impact dataset](https://github.com/mcubelab/planar-impact-dataset/tree/f24a7e3b31ad0b53652d6b2a6b26a702cc4362da/processed_data). The MATLAB structure in data_ellipse.mat has two 1,718 by 6 state matrices and two 1,718 by 3 contact Jacobian matrices. It lacks object and surface group labels. The [field guide](https://raw.githubusercontent.com/mcubelab/planar-impact-dataset/master/processed_data/README.md) describes p_true_data as an explanatory estimate of impulse. Neither this estimate nor consecutive indices supply a matched intervention.
* [Masteller, Chandler and Bower](https://zenodo.org/records/10912761). The workbook has 65 experiment summaries including impact and rebound velocities and counts of collisions. It does not provide a sequence of separate labeled launches within specimen and surface for this test.
* The same Kiernan archive includes SlowSpeedData.xlsx with 45 rows of paired full and core coefficients under a separate drop protocol. It lacks per-launch measured speed and dates. The CSV uses only the high-speed file.

# Study 1. What can an earlier collision tell a frozen predictor?

This study asks whether a trained donor history code can carry a randomized physical quantity to a recipient on a new impact. It tests a specified information route. A low error cannot establish that pretraining the donor was necessary or that the donor computes restitution.

## Physical variables and data splits

A point mass approaches a stationary wall with normal velocity −v and tangential velocity u. An observed binary flag c tells the model whether this step includes contact. The target velocities are (−v, u) on a free step and (qv, (1−λ)u) on contact. The donor loses λ = .35 of its tangential velocity. The recipient and an independent same-law parent lose .05. Both laws use the same normal restitution q. This is an idealized reset with no spin, deformation or contact-time inference.

The earlier diagnostic collision uses this episode's q. The observed history is H = (s, qs, a, b) with incoming speed s uniform on [.4, 1.8] and two unrelated distractors a and b independently uniform on [−1, 1]. The second entry is the observed rebound speed. Tangential behavior in the earlier collision is unavailable. The history is noise-free and deliberately sufficient to recover q by division. Current query X = (v, u, c) is independent of H and q. A fresh launch separates the two impacts.

During pretraining, v is uniform on [.4, 1.8], u uniform on [−1, 1], and c a fair binary draw. Each episode draws q uniformly within one of three equally probable bands [.10, .25], [.425, .575], [.75, .90]. Parent targets are the two velocities, with no auxiliary coefficient loss. Each parent gets a separate initialization and independent stream of examples.

For each evaluation split, draw 2,048 independent queries at contact and independent d uniform on [.10, .225]. Construct twins q⁻ = .5−d and q⁺ = .5+d. Both bands [.275, .4] and [.6, .725] are absent from parent training and calibration. Each pair shares X, s, a, b. Only the diagnostic rebound differs. Redraw s, a, b independently at fixed q and X, again sharing them within each pair. The primary split `fresh` uses new in-range speeds. The secondary `faster` split uses v uniform on [1.8, 2.1], beyond the training range except at the endpoint. Both are interpolation tests in q.

## Fitting and access

Each parent has an independently learned 4 → 32 → 12 tanh history encoder and a head taking that code together with X through 15 → 48 → 32 → 2 layers. Hidden layers use tanh and velocity outputs are linear. The code is computed before the current query enters the network. No q estimator, division or conservation law is built into the network. Pretraining uses 2,200 Adam steps on fresh batches of 128 with squared velocity errors. See `history.py` for fixed scaling, initialization and learning rate decay.

Freeze all parents. Generate 4,096 shared calibration histories from the training distribution paired with free steps. Both physical laws give exactly the same current response on every such step. The history encoders are independent of X by construction, so selection on current contact places **no restriction on their inputs**. Both can see the diagnostic rebound in calibration. An affine ridge map fits donor codes to recipient codes with unpenalized intercept and penalty 10⁻⁶ on squared coefficient norm for mean squared residual norm. It sees neither q labels nor impact targets. The physical equality assertion in the generator only checks the design. Learned parents need not agree exactly.

The program completes all fits in a run before drawing any evaluation examples. Separate deterministic streams indexed by seed and role make this ordering reproducible. At test time the bridge path is H → donor code → fixed affine map → fixed recipient head with X. No receiver history code enters this path. Parents and controls are evaluated separately for comparison. All predictions on this path are rowwise. No row index, twin sign, evaluation batch statistics or other twin is an input.

## Comparisons

| CSV method | Prediction path |
|---|---|
| bridge | Trained donor code and affine map into the recipient head |
| same_law | Independently trained recipient-law parent as source, own affine map |
| random | Untrained 4 → 32 → 12 encoder with the same initialization rule, own affine map |
| wide_random, wide_bias | Untrained 4 → 128 tanh features with identical random weights, respectively zero or independent Gaussian offsets of SD .5, each with its own affine map |
| raw | Scaled diagnostic history directly into affine map to recipient code |
| direct_mlp | New 4 → 32 → 12 tanh regressor from history to frozen recipient codes, trained on the same 4,096 pairs for 1,400 Adam steps with replacement |
| mean_code | Mean calibration recipient code with current X |
| permuted | Bridge codes randomly permuted across both halves of the split, with X and targets unchanged |
| swapped | Bridge codes exchanged within each pair, with X and targets unchanged |
| teacher, donor | Full recipient or donor with its own history and head |
| analytic | Privileged estimator q̂ = H₂/H₁ using known recipient update |
| no_history | Known recipient update with q fixed at the optimal .5 |

Every row is scored against recipient physics. All learned code maps get the same calibration pairs. The wide random maps have more fitted coefficients than the 12-dimensional donor map. Their comparison tests necessity under a different capacity budget. The two wide maps isolate the role of offsets at fixed width. Zero-offset tanh features are odd around the specified history center. A fair capacity claim cannot pool these controls.

## Exact bound and measurements

For any rowwise normal prediction f(X) with identical information on both twins, the two-case mean squared error is

    [(f − v(.5−d))² + (f − v(.5+d))²] / 2 = (f − .5v)² + v²d².

Thus the empirical optimum is exactly B = mean(v²d²), attained at f = .5v. Independent private randomness cannot improve this in expectation. The bound needs no fitted null. It excludes access to twin identity or ordering. With uniform speed limits L, U the population bound is (L² + LU + U²)(.10² + .10×.225 + .225²)/9.

Write Δ = 2vd and D for the predicted high-minus-low normal difference. All output errors use unscaled physical velocities. All means are within a seed and split.

| Column | Definition |
|---|---|
| floor, mse, ratio | B, normal MSE across both twins, and normal MSE divided by B |
| gain | mean(ΔD) / mean(Δ²), signed effect slope through zero |
| effect_err | RMS(D−Δ) / RMS(Δ) |
| nuisance | RMS change in normal prediction on redrawing s, a, b at fixed q and X, divided by RMS(Δ) |
| tangent_mse | Tangential MSE relative to the recipient |

Primary success for one training block requires all the following on `fresh`. Use `history.passes(rows)` with the 14 rows for that seed and split.

* The bridge uses at most .10 of B, has gain within .15 of one, relative effect error at most .20, nuisance at most .15 and tangential MSE at most .002.
* Permuting the bridge codes gives at least B in normal MSE and absolute gain at most .10.
* Exchanging histories between twins gives gain at most −.85.

These are pilot-informed practical criteria. The tangent threshold is one fifteenth of the expected whole-donor tangent discrepancy .30²/3. Swapping is a deterministic sign reversal by construction and serves as a routing check, with no independent statistical weight. Report all continuous results even on failure. Use independent training seeds as blocks and paired comparisons within seed, particularly bridge against wide_bias. The faster split is secondary. No control must lose for the information-route criterion to hold.

## Pilot record and replay

Only seeds 1800 through 1803 informed this design. An initial pilot with independent diagnostic nuisances on the two sides gave mean fresh ratios .00897 for bridge and .04070 for wide_random. The revised pilot holds nuisance fixed within twins, adds same_law and includes nonzero offsets in a second wide control. All four revised pilot blocks passed both speed splits. The biased random map beat the trained bridge in **all four** fresh blocks. The direct nonlinear regressor also beat it in block 1802. These exposed pilots are excluded from the 20-block evaluation.

| Pilot | Fresh bridge | Fresh wide_bias | Fresh teacher | Fresh direct_mlp | Faster bridge |
|---|---:|---:|---:|---:|---:|
| 1800 | .007587 | .006684 | .006417 | .013684 | .050917 |
| 1801 | .006423 | .005543 | .004966 | .007148 | .026864 |
| 1802 | .009860 | .006483 | .005991 | .007746 | .031811 |
| 1803 | .011821 | .009389 | .011293 | .014857 | .043944 |

Run beside the script with NumPy. The script sets numerical thread counts to one before importing NumPy.

```text
python -B -m unittest test_history
python -B history.py --start 1800 --n 4 --out pilot.csv
python -B history.py --start 2000 --n 20 --out history.csv
```

The tests check calibration support, exact law agreement and conflict, twin isolation, nuisance redrawing, the no-information identity, numerical derivatives, stream separation and routing after ablating the receiver encoder. The experiment can establish use of prior observations under an engineered information restriction. Even a passing result leaves open whether the source, map or recipient head does the important arithmetic.

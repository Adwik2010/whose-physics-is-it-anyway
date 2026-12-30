# Study 3. Which impulse reaches the output?

This is a controlled wiring audit with analytic parents. It asks whether a rule detects the contribution of a designated donor response to a hybrid. Every graph computes the donor response. Only the hidden routing differs. Thus a positive diagnosis concerns **use of a particular wire**, without identifying where a network learned the law or excluding another implementation.

## Data and shared observations

Each seed produces 128 calibration pairs followed by 256 fresh test pairs. A unit mass approaches a plane with normal speed u and signed tangent speed t. Each pair shares u, t and two receiver friction values. Its two restitution coefficients are drawn separately, one low and one high. Use independent uniform integer draws on the following half-open intervals and divide by 1,024.

| u | t | low e | high e | μ₀ | μ₁ |
|---|---|---|---|---|---|
| [512,2561) | [−3072,3073) | [80,340) | [650,950) | [65,145) | [280,385) |

The measured earlier normal speeds are (h, eh), with h sampled per row uniformly from {½, 1, 2}. The donor code c is their ratio eh/h. The donor computes D = (1+c)u. A local calculator independently computes L = u(1+c). An emulator computes S = (1+e)u using an independent **copy** of the same latent value, bypassing both the donor and its history. Only this audit supplies that extra copy. The route selects J. The common recipient returns

    y(J, μ) = (J−u, sign(t) max(|t|−μJ, 0)).

The ordinary path uses μ₀. Both coded responses and the shadow agree on every natural example. Each graph presents the same ordinary transcript, including input history, current state, D, L, S, parent activations, predictions, probe outputs, targets and stitched predictions. The program checks exact array equality across graphs in every block. The same calibration arrays and fits serve every graph. The ordinary classifier sees only this array dictionary. The intervention diagnostic receives physical arrays and an explicit access declaration. Neither receives graph ID, trial order within the graph loop, labels or switch settings. CSV identifiers join results to ground truth *after* scoring. This is a controlled comparison of fixed procedures. Released labels are for audit, so do not train a classifier on the row order or filenames.

### What the matched pair proves

On donor and code graphs with equal prior probability, every rule restricted to the shared observation gets the same input for opposite labels. For a forced binary rule, if the probability of “yes” given the input is p, its average probability of success is (p + 1−p)/2 = ½. Randomization independent of wiring does not help. The argument also holds conditional on answering for an independently randomized abstaining rule with nonzero coverage. Even the two upstream tests below give identical results on this pair. None of these bounds extend to a rule with access to internal routing or isolated response edits. The seven-graph panel is unbalanced. The half bound applies to the balanced pair.

## Wiring labels and targets

Primary truth is a nonzero effect on normal velocity of replacing D alone with its partner’s impulse, at fixed c, L, S and receiver settings. This target counts even a 2% contribution. Secondary truth asks if that replacement matters at **any** of the four partner settings of L and S. These labels follow from the selector before diagnosis.

| CSV graph | Selector for J | Primary | Any setting |
|---|---|---|---|
| donor | D | yes | yes |
| code | L | no | no |
| shadow | S | no | no |
| mix | .25D + .75L | yes | yes |
| weak | .02D + .98L | yes | yes |
| borderline | .08D + .92L | yes | yes |
| majority | median(D,L,S) | no | yes |

Majority ignores the first edit when L and S agree. With exactly one of L and S changed it follows D. This distinction matters when interpreting a negative result. The separate zero-gap test uses separating motion, J = 0 on both partners, so its effect label is zero for every graph.

## Lower-access comparisons

The donor exposes (u,c,D) rotated or reflected by a random orthogonal matrix. A second parent uses an independently sampled orthogonal basis and, on test cases, the partner restitution. Both parents use the same restitution on calibration impacts. Each basis is the Q factor of a 3 × 3 independent standard Gaussian draw. All fits use calibration alone. The yes/no thresholds below illustrate the errors incurred by *interpreting a score as response use*. The continuous scores remain available. These rules are operational choices for this audit, without universal calibration.

| CSV method | Score and positive criterion |
|---|---|
| cka | Centered linear CKA between the two parent activation matrices on test pairs, at least .80 |
| probe | Test R² of a linear least-squares readout of D from all three mixed donor activations, at least .95 |
| probe_uc | Same .95 threshold for an affine readout from just u and c before multiplication |
| direct | Joint velocity RMSE relative to the crossed target y(S, μ₀), divided by the RMSE gap to the partner target, at most .05 |
| stitch | Same .05 limit after mapping donor coordinates into the second parent's basis and running the hybrid |
| shuffle | Signed normal response gain after exchanging measured histories within each matched pair, at least .12 |
| code_edit | Same .12 rule after substituting the partner c directly before both D and L are computed |

The agreement-only linear stitch minimizes ordinary least squares on paired parent features. The recipient reads out physical coordinates by the inverse basis and rounds to the nearest multiple of 2⁻²⁰, the grid containing every input and impulse. This prevents roundoff from leaking route identity. It uses the decoded D and c to drive the hybrid, keeping the original u and shadow. Agreement here includes informative impacts with varying impulses. The well-specified coordinate map makes this deliberately favorable to successful stitching. Both upstream interventions change c, recompute both of its descendants and leave the emulator’s e unchanged. They are algebraically equivalent in these data.

## Factorial reference diagnostic

For each row use j₀ = (1+e)u and j₁ = (1+e′)u from its matched partner at the same u. Independently set the three **post-calculation** impulse wires to j₀ or j₁, holding c and the emulator’s coefficient fixed. Recompute the selector and receiver for both μ values. This gives 16 outputs per row. Every replacement value is natural individually. Joint wire settings can break natural correlations. No inference that these edits preserve a learned network’s support follows.

For each mask b in {0, 2, 4, 6}, let Δ = j₁ − j₀ and let P[m] be u plus mean normal output over the two frictions at mask m. The signed gain is

    g[b] = sum(Δ (P[b+1]−P[b])) / sum(Δ²).

The primary score is g[0]. The secondary score is max g[b]. The CSV also gives the single-wire local and shadow gains from masks 2 and 4 relative to 0 and both donor extrema. The same signed projection defines the upstream scores using μ₀ only. Positive and negative partner changes enter with their signs. Averaging can hide heterogeneous effects. These tests target monotone responses on the declared distribution.

Checks precede a decision. Missing isolation, nonfinite observations, empty arrays or RMS(Δ) below 10⁻⁸ cause abstention. Infer a common impulse P[m] at each mask and predict both velocity components at each μ. Take the largest RMS discrepancy across mask, friction and component, also including errors of P[0] relative to j₀ and P[7] relative to j₁. Divide by RMS(Δ). Abstain above .06, or if the predicted tangent contrast between frictions has RMS below .10 times RMS(Δ) at either endpoint. This requires an informative recipient change. Abstain for a relevant gain below −.04. Otherwise call yes at score ≥ .12, no at score ≤ .04 and abstain between. The finite margin deliberately separates the .02, .08 and .25 controls. These settings are illustrative. A no call can miss a small true effect.

| CSV method | Intervention quality |
|---|---|
| factorial | Correctly isolated, primary target |
| factorial_any | Same outputs, secondary target |
| noisy | Independent Gaussian errors with SD .015 times absolute Δ per mask, friction, row and component. Share the noise draw across graphs |
| leak | Local edit actually delivers L + .25(D−L) at **every** mask, wrongly declared isolated |
| unverified | Same contaminated arrays with isolation unconfirmed |
| damage | Unintended addition of .14 to μ when the donor bit is set |
| zero | Separating scenes with no impulse contrast |

**Exact failure under cross-talk.** On the code graph the contaminated local value equals the clean mix selector for all eight masks. The entire output tensor, including the receiver intervention, is identical. Both upstream edits preserve D = L, so they cannot resolve this ambiguity either. A physically consistent output does not certify an isolated write. Measure each actual write independently where possible. If isolation cannot be established, leave the access flag at its default.

## Reuse and replay

From the directory containing the scripts run

    python -B -m unittest test_wires
    python -B wires.py --start 4000 --n 20 --out wires.csv

For an external coupled impact model with the same physical contract, use

    from wires import diagnose
    result = diagnose(y, u, t, mu, j0, j1, isolated=True, any_context=False)

Pass numeric arrays. The vectors u, t, j0 and j1 are length N. The friction matrix mu has shape (2,N). The output y has shape (8,2,N,2) in order mask, friction, row, velocity component (normal then tangent). Mask bits 1, 2 and 4 denote partner writes to donor, local and shadow impulses. Keep all upstream codes fixed. Set isolated=True only with independent grounds to trust edit targeting. The default abstains. Shape errors raise ValueError. The result includes verdict and reason plus scores when defined. Endpoint assumptions require the all-original and all-partner edits to realize their respective reference impulses. Arbitrary learned features lack this contract unless separately justified.

The CSV has one row per seed, graph and method. Sum tp, tn, fp, fn and abstain separately. Coverage is one minus the abstention fraction. Misses (fn) exclude abstentions. Blank scores mean the check stopped before scoring. Count a seed as one paired simulation block. Twin directions, methods and graphs share draws. The blocks test numerical stability and the consequences of chosen thresholds on these fixed circuits. They are not samples from a population of real networks.

Pilot blocks 3800–3803 were used for development. All four blocks matched observations. The restricted probe scored .967–.971 despite omitting the impulse. CKA scored .535–.603. The clean primary rule detected donor and mix, missed weak, abstained for borderline and rejected code, shadow and majority. Contamination made code and majority false positives in every pilot. The wiring identities already predict the main noiseless contrasts. The 20 replay blocks are separate from these pilots.
The balanced-pair proof is conditional on matching the observed transcript. A constant calibration speed can destroy rank. After the original runs the implementation added a full-rank prerequisite and an extreme-range abstention for numerical safety. Every frozen block passed both, with outcome comparisons retained. Calibration alone does not guarantee a perfect stitch for every conceivable random draw.

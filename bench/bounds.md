# How much of a donor gain can cross-talk explain?

This is a post-protocol sensitivity calculation for Study 3. It leaves the original diagnostic and counts intact. The examples below are algebraic or hand-built. They use no new simulation blocks.

**The practical question** is whether the donor still matters if a write to it partially changes the local wire. For exact donor, local and shadow gains (.25, .75, 0), a leakage cap of .25 leaves the isolated donor weight anywhere in [0, .25]. A cap strictly below .25 forces a positive contribution. The cap has to come from independent control of the writes.

## Assumptions and estimand

Let the intended wires be D, L, S. Assume that every mask delivers D and S correctly and delivers L' = (1 − λ)L + λD, with the same unknown λ in [0, Λ] and known 0 ≤ Λ ≤ 1. Nothing else changes. Assume the receiver in wires.md and a single affine selector with nonnegative coefficients, calibrated to return j whenever all three wires equal j. Calibration at two distinct levels forces zero intercept and coefficients summing to one. Thus

    J = aD + bL' + cS,     a + b + c = 1,     a,b,c ≥ 0.

The target a is the donor gain if the write to D is isolated. The natural-context and any-context targets agree here. The three observed ideal gains at every context are

    d = a + λb,     l = (1 − λ)b,     s = c.

This follows by differencing the mask pair and projecting on Δ as in wires.md. Neither a large d nor a low physical residual bounds λ on its own.

## Sharp interval

For exact feasible gains and Λ < 1, the sharp interval for a is

    [max(0, d − Λl/(1 − Λ)), d].

For Λ = 1 the interval is [0, d], including when l = 0. To prove this, let z be the gain diverted from the local calculator through leakage. The complete restrictions on z are

    0 ≤ z ≤ d,     (1 − Λ)z ≤ Λl.

Necessity follows from z = λb. For sufficiency choose a = d − z, b = l + z, c = s and λ = z/(l + z), taking λ = 0 when b = 0. These choices generate every allowed z and the same effective selector, even before projection and at both frictions. At Λ < 1 and l = 0 there is no diversion.

### Simultaneous uncertainty on gain measurements

For wire i and context k assume the reported gain g[i,k] differs from its ideal value by at most ε[i,k]. Intersect [g − ε, g + ε] across contexts and with [0,1] to obtain [Lᵢ,Uᵢ] for i in {D,L,S}. A single reading per wire is allowed. Abstain without an interval for any empty intersection, sum of lower bounds above one or sum of upper bounds below one. Otherwise the box intersects the unit simplex. Define

    d_min = max(L_D, 1 − U_L − U_S)
    d_max = min(U_D, 1 − L_L − L_S)
    l_max = min(U_L, 1 − L_D − L_S).

For Λ < 1 the sharp interval becomes

    [max(0, d_min − Λ l_max/(1 − Λ)), d_max].

For Λ = 1 substitute zero for the lower endpoint. When d_min > 0, the lower endpoint is strictly positive exactly when Λ < d_min/(d_min + l_max). Equality already permits zero. If d_min = 0 no cap certifies positive use.

**Proof.** For a fixed d there must be room to allocate 1 − d between l and s. This gives exactly [d_min,d_max]. At d_min choose the largest feasible l, namely min(U_L, 1 − d_min − L_S). This equals l_max because substituting d_min introduces only the extra candidate U_L + U_S − L_S ≥ U_L. Thus the smallest d and largest l can occur together. Maximizing the diversion there attains the lower endpoint. Taking d_max and z = 0 attains the upper one. All intermediate values occur because the simplex, boxes and constraints on z are linear, and a = d − z is linear. This proves sharpness for the stated information about **scores**. Stronger joint constraints on raw errors may give narrower bounds.

For example, if every estimated impulse vector P[m] has RMS error at most r times RMS(Δ), the triangle inequality and Cauchy–Schwarz give simultaneous edge error at most 2r, assuming exact Δ. This is a sufficient budget and may be conservative. A Gaussian standard deviation supplies no deterministic bound. A simultaneous confidence region would instead give a coverage statement at its own level, conditional on the model.

| Reported (d,l,s) | Common error bound | Λ | Isolated a | Any positive a forced? | Study 3 margin |
|---|---:|---:|---|---|---|
| (.25,.75,0) | 0 | .25 | [0,.25] | unresolved | abstain |
| (.25,.75,0) | .01 | .20 | [.05,.26] | yes | abstain |
| (.4375,.5625,0) | 0 | .25 | [.25,.4375] | yes | yes |
| (.02,.98,0) | 0 | 0 | [.02,.02] | yes | no |

## Reuse

Run `python -B -m unittest test_bounds` beside the scripts. A score-only example follows.

```python
from bounds import gain_bounds

r = gain_bounds([0.25, 0.75, 0], leak_cap=0.20, error=0.01, assume_model=True)
assert (r["lower"], r["upper"]) == (0.05, 0.26)
assert (r["verdict"], r["margin_verdict"]) == ("yes", "abstain")
```

Pass three singleton gains in donor, local, shadow order or a (3,4) matrix with one row per wire and one column per background of the other two bits. For the latter, each row orders the masks with that wire off by increasing mask number. Supply a scalar absolute gain error or an array matching the gains. The function uses rational arithmetic on the decimal spelling of each float, then returns floating-point endpoints. Include rounding in the error budget for measured values.

For raw measurements use `audit_bounds(y, u, t, mu, j0, j1, leak_cap=..., error=..., assume_model=True)` from bounds.py. Shapes follow wires.md. It checks impulse contrast, physical residual and friction support as in that study, then intersects all twelve edge measurements. The error parameter still refers to gain errors. A (3,) input to gain_bounds cannot test agreement across contexts.

Both functions abstain by default. Supply assume_model=True only with grounds for the assumptions above. Shape errors raise ValueError. Missing, invalid or incompatible evidence yields abstention without endpoints. A feasible interval gives verdict yes if its lower bound is positive, no if its upper bound is zero and abstain otherwise. Separately, margin_verdict is yes for a lower bound at least .12, no for an upper bound at most .04 and abstain otherwise. That operational no can include small positive effects.

## Where the result breaks

* **Nonlinear routing.** The majority selector violates context agreement on the test pair, even with .25 leakage. Other violations are invisible. Take impulses 1 and 2 in both directions and λ = 1/8. A local-only piecewise linear reader mapping (1, 1.125, 1.875, 2) to (1, 1.25, 1.75, 2) exactly duplicates the clean .25 donor mixture for every mask and friction. Its isolated donor effect is zero. Assuming affinity would certify a positive effect in error.
* **Another leak path.** If the selector uses S alone and S actually receives .75S + .25D, the gains are (.25,0,.75). Under the wrong D-to-L assumption with Λ = .25 the interval collapses to [.25,.25], although a = 0. A cap on a single path needs evidence about the other writes as well.
* **Scope.** Passing the checks cannot certify constant weights, correct targeting or the absence of hidden changes. Signed projection may conceal variation across scenes. The result concerns an isolated contribution on these wires, with no inference about where a physical rule was learned.
The nonlinear example preserves diagonal calibration at the two tested levels. To preserve it everywhere, replace the nonlinear output F(x) by x + clip(F(x) − x, −|x − S|, |x − S|), with x the delivered local candidate and S the shadow. This agrees at the tested masks and equals x along x = S. Thus diagonal calibration does not repair general nonlinear identification.

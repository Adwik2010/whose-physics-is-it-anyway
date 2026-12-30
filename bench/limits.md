# How far apart must the candidates be?
Let g be RMS(D−L) over the rows used for estimation. D and L are observed normal predictions before selection. A hypothesis a in [0,1] predicts any vector

    L + b(D−L) + e,    b in [a, a+(1−a)Λ],    RMS(e) ≤ τ.

The only assumptions here are a constant convex selector, a fixed fraction of the written donor value in the delivered local value, and an RMS error ball. This includes an unknown decoder only through its error. A deterministic decoder known to the evaluator can restrict the set further.

## Exact design condition
Distinguishing local-only use from a known positive weight a for *every* admissible outcome is possible if and only if

    max(0, a−Λ) g > 2τ.

Each prediction set is a line segment thickened by an RMS ball. The nearest points on the two unthickened segments have separation max(0,a−Λ)g. If the separation exceeds 2τ, the sets are disjoint by the triangle inequality. Otherwise the midpoint of nearest points belongs to both, including equality. The nuisance fraction may differ between the two hypotheses. With a common unknown fraction fixed across several experiments, imposing joint constraints may shrink the sets.

If the realized effective b is known for evaluation, the sufficient condition for a strictly positive call for every admissible error becomes (b−Λ)g > 2τ. No threshold is inferred from the number of trials. In the first integrated in-range panel the smallest crossed g was .2220. A true clean quarter-weight at zero cap clears .04 even at that minimum. With a quarter leak and a truthful .25 cap, (.4375−.25) times .2220 still exceeds .04. These calls follow algebraically once the measured gaps and error bounds hold. A clean quarter-weight with a .25 cap is unresolved even at zero error. On the natural quarter-weight rows, .25 times the largest gap .02037 plus the largest observed error .00965 is below .02. Hence zero is always allowed. The empirical evidence is that the models attain these scales.

## Interpretation
Leakage on a written value means the local predictor delivers L + λ(D′−L). A leak proportional to D′−D instead is a distinct model. Neither the observed surface effect nor a concentration of point estimates validates either leak geometry. A linear measurement interval is conditional on the assumed information set. The natural versus written prediction study and the blinded experiment ask how an ordinary point estimate and an empirically calibrated guarantee behave, separately.

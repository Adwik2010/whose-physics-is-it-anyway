# Blinded estimator

For new measurements run `python -B estimate.py input.csv calibrate.csv predictions.csv` from this directory with Python 3. No third-party libraries or labels are required. Run the synthetic tests with `python -B test_estimate.py -v`.

The write cap is `ceil(100 * max(write) - 1e-10) / 100`. Natural cases have cap zero. The tolerance τ equals the largest decoder RMS error plus 0.002. The bounds below are conditional on these being valid limits for each case. They have no statistical coverage guarantee.

Let x = D − L and r = y − L. With constant b, mean squared error is

    M(b) = rr − 2 xr b + xx b².

The point column is the least-squares effective coefficient b, obtained by clipping xr/xx to [0,1]. If xx = 0, every b ties and the point convention is 0.5. In that case all weights are feasible if √rr ≤ τ, otherwise none are.

For xx > 0 the admissible b interval [u,v] is the intersection of [0,1] with the region between the roots of M(b) = τ², including tangencies. An empty intersection or negative discriminant indicates incompatibility. The archived scoring implementation uses scaled quadratic coefficients and the product of the roots to reduce cancellation in binary64 arithmetic. The public solver checks the sign of the minimum loss relative to the budget with rational arithmetic before calculating the roots. Supply consistent second moments from paired arrays or use the raw-array function.

For any fixed a, b ranges continuously from a to a + (1 − a) Λ as leakage ranges over [0,Λ]. This range meets [u,v] exactly when a ≤ v and a + (1 − a) Λ ≥ u. Thus the sharp interval for a is

    [max(0, (u − Λ)/(1 − Λ)), v]   if Λ < 1
    [0, v]                         if Λ = 1.

Incompatible cases retain their fitted point and have blank endpoints. The positive flag requires feasibility and a lower endpoint above 1e−10. A zero lower endpoint leaves a = 0 possible.

The six synthetic tests exercise calibration, file format, clipping, tangencies, flat loss, incompatibility, and leakage inversion. A fixed-seed test checks 30,300 candidate weights against direct loss minimization over the permitted leakage range.

## Implementation note
The original estimator and its hashes in the lock records correspond to estimate_locked.py in this release. For historical replay use the locked estimator. For new scoring use estimate.py. The updated version uses exact feasibility on decimal inputs. The regression test recovers the singleton 3/7 when the moments are 49/4096, 21/4096, 10/4096, the leak cap is zero and tolerance is 1/64. The former numerical failure concerns evaluation of that boundary. It does not affect any released decision. Do not read conditional intervals as probabilistic guarantees.

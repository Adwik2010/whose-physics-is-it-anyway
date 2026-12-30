# Crossed contact benchmark
All velocities use the frame of a stationary plane. For a unit mass let u be inward speed and t signed tangential speed. The outgoing normal speed n is eu, normal impulse J = u + n, and tangent is sign(t) max(|t| − μJ, 0). This simplified collision omits rotation and compliance. Matching the recipient's friction rule can require changing its tangent prediction.

## Data and architecture
Draw u uniformly in [.25,1], t uniformly in [−1.3,1.3]. The two sensors use Gaussian intensities of width .23 on nine centers from .05 to 1.35 and fifteen from −1.5 to 1.5. Discrete material m and surface w are independent uniform {0,1,2}. Only a reference material (m = 0) displays the dial 2(a − .55), where a is uniform [.12,.99]. Two binary indicators each encode nonreference m and w. No input names the universe. Worlds have these laws.

| World | e for m = 0 | m = 1 | m = 2 | μ for w = 0 | w = 1 | w = 2 |
|---|---|---|---|---|---|---|
| 0 | a | .24 + .09u | .61 − .04u | 0 | .08 | .22 |
| 1 | a | .95 − .08u | .54 + .05u | 0 | .43 | .29 |

Each parent gets independent 12,288 samples. For a staged net the first network sees normal sensor U and material, with 40 tanh units then k linear features h. The normal head is an affine readout of h. The tangent head sees h, U, tangent sensor and surface, with 48 and 32 tanh units. The flat network (width column 0) instead gives the first network all 38 inputs, including U twice, uses 16 linear features and gives the tangent head only h. These are structured predictors with separate heads, including the flat control. Only the two final velocities supervise the model. Adam, batch 128, 2,300 updates, initial step .003 reduced by four after 70%. All native parameters are frozen.

The common calibration bank has 2,048 fresh scenes with m = w = 0 and a varied. Thin uses a separate bank with a = .55. Agreement means equal simulator output. Models can disagree. A separate 512 cases check agreement and 512 more test joint contacts. Test with both indicators set to category 1. Exchange the material input weight rows on the donor side only and the surface input weight rows on the recipient side only, independently, to switch between categories 1 and 2. Implemented as the identical exchange of one-hot columns, including at the input to the recipient tangent head for staged models. These are targeted edits of known input ports. They are equivalent to changing material and surface labels. They do not show rewriting an internal learned law in an arbitrary network. The target uses the donor's edited e and recipient's edited μ. The other two ports remain at category 1. The fast panel repeats on u in [1,1.16]. The same scenes recur across widths, methods and directions. Native errors are under the respective own-law edits. The parent columns give each direction's donor under its material edits. The reverse direction checks that parent from the other world. They do not separately gate native error on the full four-cell grid.

## Writing hidden states
Write receiver readout n = h w + b. Given a donor output z, define P(h,z) = h + (z − hw − b)v with v = Cov(n,h)/Var(n) estimated on recipient calibration. Then vw = 1. P is an exact correction. Any two corrected anchors differ in the kernel of w. They can still change friction. No result requires a specially trained interventional loss.

Regress h on B(U,n) = [1, U, n, Un, n², Un², n³] on the common receiver bank with mean-square ridge penalty 0.000001 excluding the intercept. Call this fit F. Also regress the observed material dial on the same basis. Use the model's predicted n, never the simulator n. In the following hR and r denote native receiver features and normal, z the donor normal. The shift and nativefix corrections use the same inputs and the same normal readouts at test. The shift has an extra regression fitted on the same calibration set. The identity

    P(hR + F(U,z) − F(U,r), z) − P(hR,z) = [F(U,z) − F(U,r)] (I − wv)

isolates a learned feature difference that leaves the normal readout unchanged. With a scalar h the right side vanishes. Under h ↦ hM + a with nonsingular M, w ↦ M⁻¹w, v ↦ vM and F ↦ FM + a. The unpenalized intercept makes this last equality exact. Therefore both corrected features transform by the same coordinate change. Undo that change at the downstream head and predictions are identical. This property concerns affine coordinate changes only. The independent gradient, locking, port and coordinate tests are in test_contact.py.

| Method | Calls and access |
|---|---|
| donor, receiver, paste | Native parents or the two separate outputs pasted together. No transferred coupling in paste. |
| ridge, thin | Affine hidden match with penalty 0.00001 on weights on the respective bank. No test receiver prefix. In the flat model the receiver surface cannot reach this suffix, so failure to follow surface edits is structural. |
| clamp, cov | Ridge plus exact donor normal along the Euclidean readout or empirical covariance direction. |
| nativefix, shift | P applied to hR or hR + F(U,z) − F(U,r). Both require a native receiver prefix and normal head. |
| lift | P applied to F(U,z). Omits the native receiver context. In flat models this discards t and surface information. |
| lock, lockshift | Hold donor m fixed even when the target changes it. Apply ridge or shift. |
| replay | Output access and input editing only. Use the fitted dial regression at (U,z), clip to the known dial range and run the recipient once on that reference material with its edited surface. One donor and one receiver pass. |
| search, interp | Donor normal plus recipient tangent chosen by nearest normal or linear interpolation over 17 reference material queries with the edited surface. This is extra query access. |

## Evaluation
Each block contains two directions. For normal and tangent compute RMSE over four assignments and all scenes. For each port compute RMS error of its two-vector change across settings of the other port divided by RMS true change. For coupling take the material change in tangent only. Interaction uses the tangent mixed difference C11 − C10 − C01 + C00, normalized in the same way. This last quantity is a separate stress metric outside the gate. A high interaction error can coexist with good main effects. Base is RMS per component on the unedited pair. Joint is the fraction of scenes with all eight component errors within .05. Scale fields give the corresponding RMS denominators. Never count directions or scenes as independent fits. See protocol.md for gates and tests.

"""Post-protocol sensitivity analysis. See bounds.md for the required model."""

from fractions import Fraction

import numpy as np


def _skip(reason):
    return dict(verdict="abstain", margin_verdict="abstain", reason=reason)


def _decimal(x):

    return Fraction(str(float(x)))


def gain_bounds(gains, *, leak_cap, error, assume_model=False):
    """Sharp bounds on the isolated donor weight for the stated score boxes.

    gains is (3,) or (3,4), ordered donor, local, shadow. Four columns
    represent the four contexts of the other two bits for each wire.
    error is a simultaneous absolute tolerance, scalar or same shape.
    leak_cap bounds the fraction of D written into L at every mask.
    Declaring assume_model=True requires external grounds. See bounds.md.
    """
    g = np.asarray(gains, dtype=float)
    e = np.asarray(error, dtype=float)
    cap = np.asarray(leak_cap, dtype=float)
    if g.shape not in ((3,), (3, 4)) or e.shape not in ((), g.shape) or cap.shape:
        raise ValueError(
            "Expected gains (3,) or (3,4), matching or scalar error, scalar cap"
        )
    if not assume_model:
        return _skip("unverified")
    if not (np.isfinite(g).all() and np.isfinite(e).all() and np.isfinite(cap)):
        return _skip("incomplete")
    if (e < 0).any() or not 0 <= cap <= 1:
        return _skip("invalid_bound")
    e = np.broadcast_to(e, g.shape)
    lo, hi = [], []
    for row, tol in zip(g.reshape(3, -1), e.reshape(3, -1)):
        pairs = [(_decimal(x), _decimal(r)) for x, r in zip(row, tol)]
        lo.append(max(Fraction(0), max(x - r for x, r in pairs)))
        hi.append(min(Fraction(1), min(x + r for x, r in pairs)))
    if any(a > b for a, b in zip(lo, hi)) or sum(lo) > 1 or sum(hi) < 1:
        return _skip("incompatible")

    d_min = max(lo[0], 1 - hi[1] - hi[2])
    d_max = min(hi[0], 1 - lo[1] - lo[2])
    l_max = min(hi[1], 1 - lo[0] - lo[2])
    cap = _decimal(cap)
    lower = (
        Fraction(0) if cap == 1 else max(Fraction(0), d_min - cap * l_max / (1 - cap))
    )
    upper = d_max
    exact = "yes" if lower > 0 else "no" if upper == 0 else "abstain"
    margin = (
        "yes"
        if lower >= Fraction(12, 100)
        else "no"
        if upper <= Fraction(4, 100)
        else "abstain"
    )
    return dict(
        verdict=exact,
        margin_verdict=margin,
        reason="ambiguous" if exact == "abstain" else "identified",
        lower=float(lower),
        upper=float(upper),
        d_min=float(d_min),
        l_max=float(l_max),
    )


def audit_bounds(y, u, t, mu, j0, j1, *, leak_cap, error, assume_model=False):
    """Apply physical screens from wires.md and bound all twelve edge gains.

    error bounds gain error, not velocity error. Passing the screens cannot
    establish the assumed route class, leak geometry or error budget.
    """
    from wires import collide, norm, signed

    y, u, t, mu, j0, j1 = [np.asarray(a, dtype=float) for a in (y, u, t, mu, j0, j1)]
    n = u.size
    if (
        any(a.shape != (n,) for a in (u, t, j0, j1))
        or mu.shape != (2, n)
        or y.shape != (8, 2, n, 2)
    ):
        raise ValueError("Expected y(8,2,N,2), mu(2,N) and vectors(N)")
    if not assume_model:
        return _skip("unverified")
    if not n or not all(np.isfinite(a).all() for a in (y, u, t, mu, j0, j1)):
        return _skip("incomplete")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = j1 - j0
        scale = norm(delta)
        if not np.isfinite(scale) or scale < 1e-8:
            return _skip("no_gap")
        p = u + y[..., 0].mean(axis=1)
        fitted = collide(np.broadcast_to(p[:, None], (8, 2, n)), u, t, mu)
        residuals = [
            np.max(np.sqrt(np.mean((y - fitted) ** 2, axis=2))),
            norm(p[0] - j0),
            norm(p[7] - j1),
        ]
        supports = [norm(fitted[k, 1, :, 1] - fitted[k, 0, :, 1]) for k in (0, 7)]
        if (
            not np.isfinite(residuals + supports).all()
            or max(residuals) / scale > 0.06
            or min(supports) / scale < 0.10
        ):
            return _skip("specificity")
        gains = [
            [signed(p[m + bit] - p[m], delta) for m in range(8) if not (m & bit)]
            for bit in (1, 2, 4)
        ]
    return gain_bounds(gains, leak_cap=leak_cap, error=error, assume_model=True)

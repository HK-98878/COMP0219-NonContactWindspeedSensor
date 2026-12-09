"""Circle fitting: algebraic (Kasa) initial guess + geometric least squares. Pure numpy."""

import numpy as np


def fit_kasa(pts):
    """Algebraic fit: minimise sum (x^2 + y^2 + D x + E y + F)^2. Returns (centre (2,), r)."""
    pts = np.asarray(pts, np.float64)
    m = pts.mean(axis=0)
    p = pts - m
    A = np.column_stack((p, np.ones(len(p))))
    b = -(p ** 2).sum(axis=1)
    (Dc, Ec, Fc), *_ = np.linalg.lstsq(A, b, rcond=None)
    c = np.array([-Dc / 2.0, -Ec / 2.0])
    r = np.sqrt(max(c @ c - Fc, 0.0))
    return c + m, r


def fit_geometric(pts, centre0, r0, iters=50, tol=1e-12):
    """Levenberg-Marquardt on radial residuals |p - c| - r. Returns (centre, r, rms)."""
    pts = np.asarray(pts, np.float64)
    x = np.array([centre0[0], centre0[1], r0], np.float64)
    lam = 1e-3

    def resid(x):
        d = np.hypot(pts[:, 0] - x[0], pts[:, 1] - x[1])
        return d - x[2], d

    res, d = resid(x)
    cost = res @ res
    for _ in range(iters):
        d = np.maximum(d, 1e-12)
        J = np.column_stack(((x[0] - pts[:, 0]) / d, (x[1] - pts[:, 1]) / d, -np.ones(len(pts))))
        H = J.T @ J
        g = J.T @ res
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)), -g)
        xn = x + step
        resn, dn = resid(xn)
        costn = resn @ resn
        if costn < cost:
            x, res, d, lam = xn, resn, dn, lam * 0.3
            converged = cost - costn < tol * max(cost, 1e-30)
            cost = costn
            if converged or np.linalg.norm(step) < 1e-12:
                break
        else:
            lam *= 10.0
            if lam > 1e12:
                break
    return x[:2], float(x[2]), float(np.sqrt(cost / len(pts)))


def fit_circle(pts):
    """Kasa initial guess refined geometrically. Returns (centre (2,), r, rms_residual)."""
    c0, r0 = fit_kasa(pts)
    return fit_geometric(pts, c0, r0)

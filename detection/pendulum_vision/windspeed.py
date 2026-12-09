"""theta -> wind speed.

empirical (default): v = polyval(coeffs, sqrt(tan|theta|)), coeffs highest power
    first, e.g. [k, 0] for v = k * sqrt(tan theta). Fit with fit_empirical()
    against a reference instrument.
physical: v = sqrt(2 m g tan theta / (rho Cd A)), drag on the bob only.
"""

import math

import numpy as np

G = 9.80665


def speed(theta, ws_cfg):
    """theta (rad, scalar or array) -> v (m/s), NaN if the model isn't configured."""
    s = np.sqrt(np.tan(np.abs(np.asarray(theta, np.float64))))
    if ws_cfg.model == "empirical":
        if not ws_cfg.coeffs:
            return np.full_like(s, np.nan) if s.ndim else float("nan")
        return np.polyval(ws_cfg.coeffs, s)
    if ws_cfg.model == "physical":
        if None in (ws_cfg.mass_kg, ws_cfg.cd, ws_cfg.area_m2):
            return np.full_like(s, np.nan) if s.ndim else float("nan")
        return s * math.sqrt(2.0 * ws_cfg.mass_kg * G / (ws_cfg.rho * ws_cfg.cd * ws_cfg.area_m2))
    raise ValueError(f"unknown windspeed model {ws_cfg.model!r}")


def fit_empirical(theta, v_ref, degree=1, through_origin=True):
    """Fit v = poly(sqrt(tan theta)). Returns (coeffs highest-first, rms m/s)."""
    s = np.sqrt(np.tan(np.abs(np.asarray(theta, np.float64))))
    v = np.asarray(v_ref, np.float64)
    if through_origin:
        A = np.column_stack([s ** p for p in range(degree, 0, -1)])
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        coeffs = np.append(c, 0.0)
    else:
        coeffs = np.polyfit(s, v, degree)
    rms = float(np.sqrt(np.mean((np.polyval(coeffs, s) - v) ** 2)))
    return coeffs.tolist(), rms

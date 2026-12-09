"""In-plane bob position -> swing angle theta.

Sign convention: theta is the signed angle from the rest direction r to the
pivot->bob vector v, measured in the board frame. With the board frame of the
spec (+X along the plate, +Y down, +Z away from the camera), a bob moving
towards +X gives a POSITIVE theta when angle_sign = +1. Set
geometry.angle_sign = -1 if the board's +X points upwind, so that downwind
deflection is always positive.
"""

import numpy as np


def swing_angle(bob_xy, pivot_xy, rest_dir, sign=1):
    """bob_xy: (2,) or (N, 2) in-plane mm. Returns (theta rad, |v| mm), same leading shape."""
    b = np.asarray(bob_xy, np.float64)
    v = b - np.asarray(pivot_xy, np.float64)
    r = np.asarray(rest_dir, np.float64)
    r = r / np.linalg.norm(r)
    cross = v[..., 0] * r[1] - v[..., 1] * r[0]   # +ve when v is rotated from r towards +X (Y down)
    dot = v[..., 0] * r[0] + v[..., 1] * r[1]
    return sign * np.arctan2(cross, dot), np.hypot(v[..., 0], v[..., 1])

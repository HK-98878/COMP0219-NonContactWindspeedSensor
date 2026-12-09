"""Back-projection and ray-plane intersection (fisheye camera model).

Point-only maths: no image processing. cv2 is used only for the fisheye
(un)distortion of point coordinates.

Conventions: pose (rvec, tvec) maps board -> camera, X_c = R @ X_b + t.
"""

import cv2
import numpy as np

# Tight criteria so back-projection round trips to ~1e-9 (the default stops early).
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-14)


def undistort_normalized(px, K, D):
    """Distorted pixels (N, 2) -> normalized camera coords (N, 2), i.e. (x/z, y/z)."""
    px = np.asarray(px, np.float64).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(px, K, D, criteria=_UNDISTORT_CRITERIA).reshape(-1, 2)


def pixels_to_rays(px, K, D):
    """Distorted pixels (N, 2) -> unit ray directions in the camera frame (N, 3)."""
    xn = undistort_normalized(px, K, D)
    d = np.column_stack((xn, np.ones(len(xn))))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def project_points(pts_b, rvec, tvec, K, D):
    """Board-frame points (N, 3) -> distorted pixels (N, 2)."""
    pts = np.asarray(pts_b, np.float64).reshape(-1, 1, 3)
    out, _ = cv2.fisheye.projectPoints(pts, np.asarray(rvec, np.float64).reshape(3, 1),
                                       np.asarray(tvec, np.float64).reshape(3, 1), K, D)
    return out.reshape(-1, 2)


def rotation(rvec):
    return cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))[0]


def intersect_plane(rays_c, rvec, tvec, z0, min_dot=1e-3):
    """Intersect camera rays with the board-frame plane Z = z0.

    rays_c: (N, 3) directions in the camera frame (need not be unit).
    Returns (P_b (N, 3), ok (N,) bool). ok is False where the ray is (nearly)
    parallel to the plane or the intersection is behind the camera; those rows
    of P_b are NaN.
    """
    R = rotation(rvec)
    t = np.asarray(tvec, np.float64).ravel()
    C_b = -R.T @ t                    # camera centre in board frame
    d_b = np.asarray(rays_c, np.float64).reshape(-1, 3) @ R   # == (R.T @ d.T).T
    dn = d_b / np.linalg.norm(d_b, axis=1, keepdims=True)
    dz = d_b[:, 2]
    ok = np.abs(dn[:, 2]) > min_dot
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z0 - C_b[2]) / dz
        ok &= s > 0
        P = C_b + s[:, None] * d_b
    P[~ok] = np.nan
    return P, ok


def sphere_centre_ray(outline_px, K, D):
    """Ray through the centre of a sphere, from points on its image outline.

    The outline of a sphere is where a cone of rays, with its apex at the camera
    centre and its axis through the sphere centre, touches the sphere. Every
    outline ray makes the same angle alpha with that axis, so the unit outline
    rays lie on a circle on the unit sphere, i.e. in one plane whose normal is the
    axis. The fit is therefore the smallest-variance direction of the unit rays.

    This is exact for any lens model (the rays are undistorted first) and avoids
    the perspective offset between the outline's centre and the sphere centre.

    Returns (axis (3,) unit vector in the camera frame, alpha in radians).
    """
    u = pixels_to_rays(outline_px, K, D)
    m = u.mean(axis=0)
    cov = (u - m).T @ (u - m)
    _, vecs = np.linalg.eigh(cov)
    a = vecs[:, 0]
    if a @ m < 0:
        a = -a
    alpha = float(np.arccos(np.clip(np.mean(u @ a), -1.0, 1.0)))
    return a, alpha


def circle_points(cx, cy, r, n=24):
    """n points on an image circle (for sphere_centre_ray)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t)))

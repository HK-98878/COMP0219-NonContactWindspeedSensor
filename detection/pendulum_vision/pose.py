"""Board pose: per-frame, static (stacked multi-frame) and dynamic (smoothed).

The camera uses the fisheye model, which solvePnP does not support. Image points
are therefore undistorted first and the PnP solved on an ideal pinhole camera
with no distortion. The undistorted points are kept at a virtual focal length of
fx (not normalized to f = 1): with residuals ~1e-4, solvePnPRefineLM's default
epsilon test stops long before convergence. Reprojection errors are reported in
real pixels by reprojecting through the fisheye model.
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry

_LM_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


@dataclass
class Pose:
    rvec: np.ndarray            # (3,) board -> camera
    tvec: np.ndarray            # (3,) mm
    reproj_px: float            # RMS corner reprojection error, pixels
    ambiguous: bool = False     # IPPE's two solutions nearly equally good
    n_points: int = 0

    @property
    def R(self):
        return geometry.rotation(self.rvec)


def reprojection_rms(obj, img_px, rvec, tvec, K, D):
    proj = geometry.project_points(obj, rvec, tvec, K, D)
    return float(np.sqrt(np.mean(np.sum((proj - img_px) ** 2, axis=1))))


def _ideal(img_px, K, D):
    """Undistorted points on a virtual pinhole camera with focal length fx (no distortion)."""
    f = float(K[0, 0])
    return geometry.undistort_normalized(img_px, K, D) * f, np.diag([f, f, 1.0])


def _solve(obj, img_px, K, D, ambiguity_ratio):
    """IPPE on undistorted points, then LM refine. Returns (rvec, tvec, ambiguous) or None."""
    pts, Kv = _ideal(img_px, K, D)
    obj32 = np.ascontiguousarray(obj, np.float64).reshape(-1, 1, 3)
    nrm = np.ascontiguousarray(pts, np.float64).reshape(-1, 1, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj32, nrm, Kv, None, flags=cv2.SOLVEPNP_IPPE)
    if not n:
        return None
    errs = np.asarray(errs).ravel()
    order = np.argsort(errs)
    best = order[0]
    ambiguous = bool(len(errs) > 1 and errs[order[1]] < ambiguity_ratio * max(errs[best], 1e-15))
    rvec, tvec = rvecs[best].copy(), tvecs[best].copy()
    rvec, tvec = cv2.solvePnPRefineLM(obj32, nrm, Kv, None, rvec, tvec, _LM_CRITERIA)
    return rvec.ravel(), tvec.ravel(), ambiguous


def solve_pose(obj, img_px, K, D, ambiguity_ratio=1.1):
    """Single-frame pose from board correspondences. Returns Pose or None."""
    out = _solve(obj, img_px, K, D, ambiguity_ratio)
    if out is None:
        return None
    rvec, tvec, amb = out
    return Pose(rvec, tvec, reprojection_rms(obj, img_px, rvec, tvec, K, D), amb, len(obj))


def rotation_angle_between(rvec_a, rvec_b):
    """Angle (rad) of the relative rotation between two poses."""
    Rr = geometry.rotation(rvec_a).T @ geometry.rotation(rvec_b)
    return float(np.arccos(np.clip((np.trace(Rr) - 1.0) / 2.0, -1.0, 1.0)))


def solve_static(observations, K, D, ambiguity_ratio=1.1):
    """One pose from many frames of a fixed camera.

    observations: list of (obj (N,3), img_px (N,2)). All frames' points are
    stacked (object points repeated) into a single PnP solve.
    Returns (Pose, spread) where spread = {"rot_std_deg", "trans_std_mm", "n_frames"}
    describes how much the individual per-frame poses scatter around it.
    """
    obj = np.concatenate([o for o, _ in observations])
    img = np.concatenate([i for _, i in observations])
    out = _solve(obj, img, K, D, ambiguity_ratio)
    if out is None:
        return None, None
    rvec, tvec, amb = out
    pose = Pose(rvec, tvec, reprojection_rms(obj, img, rvec, tvec, K, D), amb, len(obj))

    rots, trans = [], []
    for o, i in observations:
        p = solve_pose(o, i, K, D, ambiguity_ratio)
        if p is not None:
            rots.append(np.degrees(rotation_angle_between(rvec, p.rvec)))
            trans.append(np.linalg.norm(p.tvec - tvec))
    spread = {
        "rot_std_deg": float(np.sqrt(np.mean(np.square(rots)))) if rots else float("nan"),
        "trans_std_mm": float(np.sqrt(np.mean(np.square(trans)))) if trans else float("nan"),
        "n_frames": len(observations),
    }
    return pose, spread


# ------------------------------------------------------------- dynamic mode

def _rvec_to_quat(rvec):
    rvec = np.asarray(rvec, np.float64).ravel()
    th = np.linalg.norm(rvec)
    if th < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = rvec / th
    return np.concatenate(([np.cos(th / 2)], np.sin(th / 2) * ax))


def _quat_to_rvec(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    th = 2.0 * np.arctan2(s, q[0])
    return q[1:] / s * th


def mean_rotation(rvecs):
    """Rotation average (Markley: principal eigenvector of sum q q^T; sign-invariant)."""
    Q = np.array([_rvec_to_quat(r) for r in rvecs])
    _, vecs = np.linalg.eigh(Q.T @ Q)
    return _quat_to_rvec(vecs[:, -1])


class DynamicPoseFilter:
    """Sliding-window mean of per-frame poses (rotation averaged on SO(3))."""

    def __init__(self, window):
        self.buf = deque(maxlen=max(1, int(window)))

    def reset(self):
        self.buf.clear()

    def update(self, pose):
        self.buf.append(pose)
        rvec = mean_rotation([p.rvec for p in self.buf])
        tvec = np.mean([p.tvec for p in self.buf], axis=0)
        return Pose(rvec, tvec, float(np.mean([p.reproj_px for p in self.buf])),
                    any(p.ambiguous for p in self.buf), pose.n_points)

    def current(self):
        if not self.buf:
            return None
        rvec = mean_rotation([p.rvec for p in self.buf])
        tvec = np.mean([p.tvec for p in self.buf], axis=0)
        return Pose(rvec, tvec, float(np.mean([p.reproj_px for p in self.buf])), False, 0)

"""Bob (orange sphere) -> ray through the sphere centre, in the camera frame.

The ball is found in the raw (distorted) frame by BallTracker (ROI tracking +
RANSAC circle fit). Points on the fitted outline are back-projected and the
sphere-centre ray is the axis of the cone they form (geometry.sphere_centre_ray).
Only these few points are undistorted, never the frame.

For a sphere the tracked feature is its centre, which lies in the swing plane,
so z_bob should normally equal z_swing.
"""

from dataclasses import dataclass
import math

import numpy as np

from ball_tracker import BallTracker  # detection/ball_tracker.py (run from detection/)

from . import geometry


@dataclass
class BobObservation:
    cx: float           # fitted image circle (distorted pixels)
    cy: float
    r: float
    coverage: float
    mode: str           # BallTracker search mode, "roi" or "full"
    ray_c: np.ndarray   # (3,) unit ray to the sphere centre, camera frame
    alpha: float        # angular radius of the sphere (rad)

    def distance_mm(self, radius_mm):
        """Camera-to-centre distance implied by the angular size (needs the real radius)."""
        return radius_mm / math.sin(self.alpha) if self.alpha > 0 else float("nan")


class SphereBob:
    def __init__(self, bob_cfg, K, D):
        self.K, self.D = K, D
        self.n = int(bob_cfg.outline_samples)
        ranges = [(tuple(lo), tuple(hi)) for lo, hi in bob_cfg.hsv_ranges]
        self.tracker = BallTracker(ranges, r_min=bob_cfg.r_min_px, r_max=bob_cfg.r_max_px)

    def reset(self):
        self.tracker.reset()

    def locate(self, frame):
        c = self.tracker.update(frame)
        if c is None:
            return None
        pts = geometry.circle_points(c.cx, c.cy, c.r, self.n)
        ray, alpha = geometry.sphere_centre_ray(pts, self.K, self.D)
        return BobObservation(c.cx, c.cy, c.r, c.coverage, c.mode, ray, alpha)

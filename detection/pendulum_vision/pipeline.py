"""Per-frame processing shared by run.py and calibrate_rig.py.

frame -> board pose (static or dynamic) -> bob sphere-centre ray -> intersection
with the bob plane (z_bob) -> in-plane position (mm) -> theta.

Static mode: the first `static_frames` frames with a good board detection are
stacked into one pose, which is then frozen. Only the bob is processed per frame
after that, which keeps the per-frame cost low enough for 120 fps. Every
`recheck_interval_s` the board is detected again; if the frozen pose no longer
reprojects the corners within `moved_threshold_px`, the frame is flagged
camera_moved and a new pose is collected (the old one is used meanwhile,
flagged pose_stale).

Dynamic mode: board detection + PnP on every frame, smoothed over a window.
ArUco detection on the full frame is the expensive step here, so expect a lower
frame rate than static mode.
"""

from dataclasses import dataclass, field

import numpy as np

from . import geometry
from .angle import swing_angle
from .board import BoardDetector
from .bob import SphereBob
from .pose import DynamicPoseFilter, reprojection_rms, solve_pose, solve_static


@dataclass
class Measurement:
    t: float
    bob: object = None                  # BobObservation or None
    bob_xy: np.ndarray | None = None    # in-plane position, board frame, mm
    theta: float = float("nan")         # rad
    eff_length: float = float("nan")    # |bob - pivot|, mm
    reproj_px: float = float("nan")     # pose reprojection error
    pose: object = None
    flags: list = field(default_factory=list)


class PendulumPipeline:
    def __init__(self, cfg, K, D):
        self.cfg = cfg
        self.K, self.D = K, D
        self.board = BoardDetector(cfg)
        self.bob = SphereBob(cfg.bob, K, D)
        self.pose = None
        self.spread = None
        self._obs = []
        self._collecting = cfg.pose.mode == "static"
        self._last_check = None
        self._dyn = DynamicPoseFilter(cfg.pose.dynamic_window) if cfg.pose.mode == "dynamic" else None
        self.on_static_pose = None      # optional callback(pose, spread)

    @property
    def ready(self):
        return self.pose is not None

    # ---------------------------------------------------------------- pose
    def _good_detection(self, frame):
        det = self.board.detect(frame)
        if det is None:
            return None, None
        obj, img, _ = det
        p = solve_pose(obj, img, self.K, self.D, self.cfg.pose.ambiguity_ratio)
        if p is None or p.reproj_px > self.cfg.pose.max_reproj_error_px:
            return det, None
        return det, p

    def _update_static(self, t, frame, flags):
        pc = self.cfg.pose
        if self._collecting:
            det, p = self._good_detection(frame)
            if p is not None:
                self._obs.append(det[:2])
            if len(self._obs) >= pc.static_frames:
                pose, spread = solve_static(self._obs, self.K, self.D, pc.ambiguity_ratio)
                self._obs = []
                if pose is not None:
                    self.pose, self.spread = pose, spread
                    self._collecting = False
                    self._last_check = t
                    if self.on_static_pose:
                        self.on_static_pose(pose, spread)
            if self._collecting:
                flags.append("pose_stale" if self.pose is not None else "pose_init")
            return
        if pc.recheck_interval_s > 0 and t - self._last_check >= pc.recheck_interval_s:
            self._last_check = t
            det = self.board.detect(frame)
            if det is None:
                flags.append("board_not_found")
            else:
                rms = reprojection_rms(det[0], det[1], self.pose.rvec, self.pose.tvec, self.K, self.D)
                if rms > pc.moved_threshold_px:
                    flags.append("camera_moved")
                    self._collecting = True

    def _update_dynamic(self, frame, flags):
        _, p = self._good_detection(frame)
        if p is not None:
            self.pose = self._dyn.update(p)
        else:
            self.pose = self._dyn.current()
            flags.append("pose_held" if self.pose is not None else "pose_init")

    # ------------------------------------------------------------- per frame
    def process(self, t, frame):
        m = Measurement(t)
        if self.cfg.pose.mode == "static":
            self._update_static(t, frame, m.flags)
        else:
            self._update_dynamic(frame, m.flags)
        m.pose = self.pose

        obs = self.bob.locate(frame)   # always run, so the tracker is locked on when the pose arrives
        m.bob = obs
        if obs is None:
            m.flags.append("no_bob")
        if self.pose is None:
            return m
        m.reproj_px = self.pose.reproj_px
        if self.pose.ambiguous:
            m.flags.append("pose_ambiguous")
        if obs is None:
            return m

        g = self.cfg.geometry
        P, ok = geometry.intersect_plane(obs.ray_c[None], self.pose.rvec, self.pose.tvec, g.z_bob)
        if not ok[0]:
            m.flags.append("bad_ray")
            return m
        m.bob_xy = P[0, :2]

        if self.cfg.bob.radius_mm:
            # Distance from the plane intersection vs from the ball's angular size.
            cam_b = -self.pose.R.T @ self.pose.tvec
            d_plane = np.linalg.norm(P[0] - cam_b)
            d_size = obs.distance_mm(self.cfg.bob.radius_mm)
            if abs(d_size / d_plane - 1.0) > 0.1:
                m.flags.append("size_mismatch")

        if g.pivot_xy is not None:
            if g.rest_direction is not None:
                m.theta, m.eff_length = swing_angle(m.bob_xy, g.pivot_xy, g.rest_direction, g.angle_sign)
                m.theta, m.eff_length = float(m.theta), float(m.eff_length)
            else:
                m.eff_length = float(np.linalg.norm(m.bob_xy - np.asarray(g.pivot_xy)))
            if g.eff_length and abs(m.eff_length - g.eff_length) > 0.05 * g.eff_length:
                m.flags.append("length_off")
        return m

"""Debug rendering on the raw (distorted) frame: board axes, bob, pivot, swing circle, theta."""

import math

import cv2
import numpy as np

from . import geometry


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def draw(frame, m, cfg, K, D, trail=None):
    out = frame.copy()
    pose = m.pose
    if pose is not None:
        # Board axes (X red, Y green, Z blue), 30 mm, projected through the fisheye model
        ax = geometry.project_points(np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0], [0, 0, 30]], float),
                                     pose.rvec, pose.tvec, K, D)
        for i, col in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
            cv2.line(out, _pt(ax[0]), _pt(ax[i]), col, 2, cv2.LINE_AA)
        g = cfg.geometry
        if g.pivot_xy is not None:
            z = g.z_swing
            piv = geometry.project_points(np.array([[*g.pivot_xy, z]]), pose.rvec, pose.tvec, K, D)[0]
            cv2.drawMarker(out, _pt(piv), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
            L = g.eff_length or (m.eff_length if np.isfinite(m.eff_length) else None)
            if L:
                a = np.linspace(-math.pi / 3, math.pi / 3, 61)
                r = np.asarray(g.rest_direction or (0.0, 1.0))
                rot = np.stack((np.cos(a), np.sin(a)), 1)
                dirs = np.column_stack((r[0] * rot[:, 0] - r[1] * rot[:, 1], r[0] * rot[:, 1] + r[1] * rot[:, 0]))
                arc = np.column_stack((np.asarray(g.pivot_xy) + L * dirs, np.full(len(a), z)))
                pts = geometry.project_points(arc, pose.rvec, pose.tvec, K, D)
                cv2.polylines(out, [np.round(pts).astype(np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA)
                if m.bob is not None:
                    cv2.line(out, _pt(piv), (int(m.bob.cx), int(m.bob.cy)), (255, 255, 255), 1, cv2.LINE_AA)
        if trail is not None and len(trail) > 1:
            tr = np.column_stack((np.asarray(trail), np.full(len(trail), g.z_bob)))
            pts = geometry.project_points(tr, pose.rvec, pose.tvec, K, D)
            cv2.polylines(out, [np.round(pts).astype(np.int32)], False, (0, 255, 255), 1, cv2.LINE_AA)
    if m.bob is not None:
        cv2.circle(out, (int(round(m.bob.cx)), int(round(m.bob.cy))), int(round(m.bob.r)), (255, 255, 255), 1, cv2.LINE_AA)
    txt = f"theta {math.degrees(m.theta):+7.3f} deg" if np.isfinite(m.theta) else "theta --"
    if np.isfinite(m.eff_length):
        txt += f"  L {m.eff_length:6.1f} mm"
    cv2.putText(out, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if m.flags:
        cv2.putText(out, " ".join(m.flags), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return out

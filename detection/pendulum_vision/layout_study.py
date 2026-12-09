"""Simulate how the marker layout limits theta accuracy, before printing a plate.

Each trial: a camera view (varied distance, pitch, yaw, roll), the board corners
projected through the real fisheye intrinsics with a FIXED random error per
corner (systematic corner bias, which frame averaging does not remove), a pose
solve, then the pendulum ball's true centre ray intersected with the swing plane
using that pose. Reports pose rotation error and theta error. The bob itself is
assumed perfect, so this isolates the board's contribution.

    cd detection
    python -m pendulum_vision.layout_study                         # board from config.yaml
    python -m pendulum_vision.layout_study --add-marker 220,120,20 # try an extra marker (x,y,side mm)
    python -m pendulum_vision.layout_study --pivot 150,-60 --length 220 --z-swing -30 --corner-err 0.3
"""

import argparse

import cv2
import numpy as np

from . import geometry
from .angle import swing_angle
from .board import marker_object_points
from .camera import crop_intrinsics, load_intrinsics
from .config import MarkerCfg, load_config
from .pose import rotation_angle_between, solve_pose

# (pitch, yaw, roll) deg relative to looking straight at the plate, distance factor
VIEWS = [(0, 0, 0, 1.0), (0, 30, 0, 1.0), (0, -30, 5, 1.0), (20, 0, 0, 0.9), (-20, 15, -8, 1.1),
         (10, -25, 10, 0.85), (15, 20, 0, 1.0), (-10, -15, 5, 1.2)]
DEFAULT_CROP = (696, 528, 2664, 1980)   # assumed 1332x990 crop on the HQ camera


def euler(p, y, r):
    return cv2.Rodrigues(np.array([p, 0, 0], float))[0], cv2.Rodrigues(np.array([0, y, 0], float))[0], \
        cv2.Rodrigues(np.array([0, 0, r], float))[0]


def look_pose(target, dist, p, y, r):
    Rx, Ry, Rz = euler(p, y, r)
    R = Rz @ Ry @ Rx
    t = np.array([0, 0, dist]) - R @ np.asarray(target, float)
    return cv2.Rodrigues(R)[0].ravel(), t


def study(obj, K, D, pivot, length, z, dist, corner_err, trials, thetas, seed=0):
    rng = np.random.default_rng(seed)
    corners_xy = obj[:, :2]
    target = np.mean(np.vstack((corners_xy, [pivot[0], pivot[1] + length])), axis=0)
    target = np.array([target[0], target[1], 0.0])
    rot_err, th_err, skipped = [], [], 0
    for k in range(trials):
        p, y, r, f = VIEWS[k % len(VIEWS)]
        rvec, tvec = look_pose(target, dist * f, *np.radians([p, y, r]))
        px = geometry.project_points(obj, rvec, tvec, K, D)
        if (px < 0).any() or (px[:, 0] >= 2 * K[0, 2]).any() or (px[:, 1] >= 2 * K[1, 2]).any():
            skipped += 1
            continue
        pose = solve_pose(obj, px + rng.normal(0, corner_err, px.shape), K, D)
        rot_err.append(np.degrees(rotation_angle_between(pose.rvec, rvec)))
        R = geometry.rotation(rvec)
        for th in thetas:
            b = np.array([pivot[0] + length * np.sin(th), pivot[1] + length * np.cos(th), z])
            ray = R @ b + tvec
            P, ok = geometry.intersect_plane(ray[None], pose.rvec, pose.tvec, z)
            th_err.append(np.degrees(swing_angle(P[0, :2], pivot, (0.0, 1.0))[0] - th))
    return np.array(rot_err), np.abs(th_err), skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--add-marker", action="append", default=[], help="x,y,side (mm); repeatable")
    ap.add_argument("--pivot", default=None, help="x,y mm in the board frame (default: config/rig, else 150,-60)")
    ap.add_argument("--length", type=float, default=None, help="pendulum length mm (default: rig, else 220)")
    ap.add_argument("--z-swing", type=float, default=None)
    ap.add_argument("--distance", type=float, default=650.0, help="nominal camera distance mm")
    ap.add_argument("--corner-err", type=float, default=0.3, help="per-corner error sigma, px")
    ap.add_argument("--trials", type=int, default=64)
    ap.add_argument("--max-theta", type=float, default=25.0, help="deg")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    intr = load_intrinsics(cfg.resolve(cfg.camera.calibration_file))
    K = crop_intrinsics(intr["K"], cfg.camera.scaler_crop or DEFAULT_CROP, cfg.camera.resolution)
    g = cfg.geometry
    pivot = np.array([float(v) for v in args.pivot.split(",")]) if args.pivot else \
        np.asarray(g.pivot_xy if g.pivot_xy is not None else (150.0, -60.0))
    length = args.length or g.eff_length or 220.0
    z = g.z_swing if args.z_swing is None else args.z_swing
    thetas = np.radians(np.linspace(-args.max_theta, args.max_theta, 9))

    markers = list(cfg.markers)
    extra = []
    for i, s in enumerate(args.add_marker):
        x, y, side = (float(v) for v in s.split(","))
        extra.append(MarkerCfg(1000 + i, side, (x, y)))
    layouts = [("config board", markers)]
    if extra:
        layouts.append(("config board + extra marker(s)", markers + extra))

    print(f"pivot ({pivot[0]:g}, {pivot[1]:g}) mm, length {length:g} mm, z_swing {z:g} mm, camera ~{args.distance:g} mm, "
          f"corner error {args.corner_err} px, {args.trials} trials, theta +-{args.max_theta:g} deg")
    for name, ms in layouts:
        obj = np.concatenate([marker_object_points(m) for m in ms]).astype(np.float64)
        rot, th, skipped = study(obj, K, intr["D"], pivot, length, z, args.distance,
                                 args.corner_err, args.trials, thetas)
        print(f"{name:32s} rot err mean {rot.mean():.3f} deg | theta err mean {th.mean():.3f}  "
              f"p95 {np.percentile(th, 95):.3f}  max {th.max():.3f} deg"
              + (f"  ({skipped} views skipped: markers out of frame)" if skipped else ""))


if __name__ == "__main__":
    main()

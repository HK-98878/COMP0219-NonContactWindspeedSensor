"""Rig calibration. Results go to rig_calibration.yaml next to config.yaml.

    cd detection
    # 1. No wind: swing the pendulum by hand, as wide as is safe (>= +-15 deg), then:
    python -m pendulum_vision.calibrate_rig pivot --seconds 20
    # 2. No wind, bob at rest:
    python -m pendulum_vision.calibrate_rig zero --seconds 2

Both accept --source to use a recording instead of the live camera.
"""

import argparse
import faulthandler
import math

import cv2
import numpy as np

from . import overlay
from .camera import open_source
from .circlefit import fit_circle
from .config import load_config, save_rig
from .pipeline import PendulumPipeline
from .run import print_pose_report


def collect(cfg, source, seconds, show):
    """Run the pipeline until the pose is frozen, then collect `seconds` of bob positions."""
    src, _ = open_source(cfg, source)
    pipe = PendulumPipeline(cfg, src.K, src.D)
    pipe.on_static_pose = print_pose_report
    pts, t_start = [], None
    print("estimating board pose ..." if cfg.pose.mode == "static" else "collecting ...")
    try:
        while True:
            fr = src.read()
            if fr is None:
                break
            t, frame = fr
            m = pipe.process(t, frame)
            if pipe.ready and m.bob_xy is not None and "pose_stale" not in m.flags:
                if t_start is None:
                    t_start = t
                    print(f"collecting bob positions for {seconds:g} s ...")
                pts.append(m.bob_xy)
            if show:
                cv2.imshow("calibrate", overlay.draw(frame, m, cfg, src.K, src.D, pts[-240:]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if t_start is not None and t - t_start >= seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if show:
            cv2.destroyAllWindows()
    return np.asarray(pts), pipe


def cmd_pivot(cfg, args):
    pts, _ = collect(cfg, args.source, args.seconds, args.show)
    if len(pts) < 20:
        raise SystemExit(f"only {len(pts)} bob positions collected, need more")
    centre, r, rms = fit_circle(pts)
    # Angular coverage of the samples about the fitted centre
    ang = np.arctan2(pts[:, 0] - centre[0], pts[:, 1] - centre[1])
    span = math.degrees(ang.max() - ang.min())
    print(f"pivot_xy = ({centre[0]:.3f}, {centre[1]:.3f}) mm, effective length {r:.3f} mm, "
          f"RMS radial residual {rms:.3f} mm, {len(pts)} points spanning {span:.1f} deg")
    if span < 30:
        print("warning: swing span < 30 deg (+-15): the pivot estimate will be poorly constrained")
    exp = cfg.geometry.expected_pivot_xy
    if exp is not None:
        d = float(np.linalg.norm(centre - np.asarray(exp)))
        print(f"distance from expected pivot {exp}: {d:.2f} mm" + ("  WARNING: > 5 mm" if d > 5 else ""))
    save_rig(cfg, pivot_xy=centre, eff_length=float(r), pivot_fit_rms_mm=float(rms),
             pivot_span_deg=float(span))
    print(f"saved to {cfg.rig_path}")


def cmd_zero(cfg, args):
    if cfg.geometry.pivot_xy is None:
        raise SystemExit("run the pivot calibration first")
    pts, _ = collect(cfg, args.source, args.seconds, args.show)
    if len(pts) < 5:
        raise SystemExit(f"only {len(pts)} bob positions collected, need more")
    b = pts.mean(axis=0)
    v = b - np.asarray(cfg.geometry.pivot_xy)
    r = v / np.linalg.norm(v)
    jitter = float(np.sqrt(np.mean(np.sum((pts - b) ** 2, axis=1))))
    tilt = math.degrees(math.atan2(r[0], r[1]))
    print(f"rest_direction = ({r[0]:.6f}, {r[1]:.6f}) ({tilt:+.3f} deg from board +Y), "
          f"rest position RMS scatter {jitter:.3f} mm over {len(pts)} frames")
    if jitter > 1.0:
        print("warning: bob was moving during zero calibration (scatter > 1 mm)")
    save_rig(cfg, rest_direction=r, rest_scatter_mm=jitter)
    print(f"saved to {cfg.rig_path}")


def main(argv=None):
    faulthandler.enable()   # print the Python stack if OpenCV / libcamera segfaults
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pivot", "zero"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="override camera.source")
    ap.add_argument("--seconds", type=float, default=None, help="collection time (default 20 pivot / 2 zero)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)
    if args.seconds is None:
        args.seconds = 20.0 if args.command == "pivot" else 2.0
    cfg = load_config(args.config)
    (cmd_pivot if args.command == "pivot" else cmd_zero)(cfg, args)


if __name__ == "__main__":
    main()

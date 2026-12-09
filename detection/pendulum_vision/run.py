"""Main pipeline: camera / video -> CSV of t, theta, v and quality flags.

    cd detection
    python -m pendulum_vision.run --config config.yaml --out run.csv [--show] [--overlay-video out.mp4]
    python -m pendulum_vision.run --source recording.mp4 --out run.csv

Needs the rig calibrated first (python -m pendulum_vision.calibrate_rig pivot / zero).
"""

import argparse
import faulthandler
from collections import deque
import csv
import math
import time

import cv2
import numpy as np

from . import overlay, windspeed
from .camera import open_source
from .config import load_config
from .pipeline import PendulumPipeline

COLUMNS = ["t", "theta_rad", "theta_deg", "v_ms", "v_filtered_ms", "bob_x_mm", "bob_y_mm",
           "eff_length_mm", "reproj_err_px", "flags"]


def print_pose_report(pose, spread, intr_rms=None):
    print(f"[pose] frozen: reproj {pose.reproj_px:.3f} px over {pose.n_points} points, "
          f"spread rot {spread['rot_std_deg']:.4f} deg / trans {spread['trans_std_mm']:.3f} mm "
          f"({spread['n_frames']} frames), distance {np.linalg.norm(pose.tvec):.1f} mm"
          + ("  AMBIGUOUS" if pose.ambiguous else ""))


def main(argv=None):
    faulthandler.enable()   # print the Python stack if OpenCV / libcamera segfaults
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="override camera.source (picamera, video file or image glob)")
    ap.add_argument("--out", default="run.csv")
    ap.add_argument("--show", action="store_true", help="live overlay window (slows things down)")
    ap.add_argument("--overlay-video", help="write the overlay to this video file")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    g = cfg.geometry
    if g.pivot_xy is None or g.rest_direction is None:
        print("warning: pivot / rest direction not calibrated, theta will be NaN "
              "(run python -m pendulum_vision.calibrate_rig pivot, then zero)")
    src, intr = open_source(cfg, args.source)
    print(f"intrinsics RMS {intr['rms']:.3f} px (at calibration resolution)")
    pipe = PendulumPipeline(cfg, src.K, src.D)
    pipe.on_static_pose = print_pose_report

    win = deque(maxlen=max(1, cfg.windspeed.filter_window))
    trail = deque(maxlen=240)
    writer_v = None
    n = 0
    stats = {"theta": [], "L": [], "t0": time.perf_counter()}
    try:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            while True:
                fr = src.read()
                if fr is None:
                    break
                t, frame = fr
                m = pipe.process(t, frame)
                v = float(windspeed.speed(m.theta, cfg.windspeed)) if np.isfinite(m.theta) else float("nan")
                if np.isfinite(m.theta):
                    win.append(m.theta)
                    stats["theta"].append(m.theta)
                    stats["L"].append(m.eff_length)
                v_f = float(windspeed.speed(np.mean(win), cfg.windspeed)) if win else float("nan")
                bx, by = (m.bob_xy if m.bob_xy is not None else (float("nan"), float("nan")))
                w.writerow([f"{t:.6f}", f"{m.theta:.6f}", f"{math.degrees(m.theta):.4f}", f"{v:.4f}",
                            f"{v_f:.4f}", f"{bx:.3f}", f"{by:.3f}", f"{m.eff_length:.3f}",
                            f"{m.reproj_px:.3f}", "|".join(m.flags)])
                if m.bob_xy is not None:
                    trail.append(m.bob_xy)
                if args.show or args.overlay_video:
                    img = overlay.draw(frame, m, cfg, src.K, src.D, trail)
                    if args.overlay_video:
                        if writer_v is None:
                            writer_v = cv2.VideoWriter(args.overlay_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                       30, (img.shape[1], img.shape[0]))
                        writer_v.write(img)
                    if args.show:
                        cv2.imshow("pendulum", img)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                n += 1
                if args.max_frames and n >= args.max_frames:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if writer_v is not None:
            writer_v.release()
        if args.show:
            cv2.destroyAllWindows()

    dt = time.perf_counter() - stats["t0"]
    print(f"{n} frames in {dt:.1f} s ({n / max(dt, 1e-9):.1f} fps) -> {args.out}")
    if stats["theta"]:
        th = np.degrees(stats["theta"])
        L = np.asarray(stats["L"])
        print(f"theta mean {th.mean():+.3f} deg, std {th.std():.3f} deg; "
              f"effective length mean {L.mean():.2f} mm, std {L.std():.3f} mm")


if __name__ == "__main__":
    main()

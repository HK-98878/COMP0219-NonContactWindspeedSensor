"""Main pipeline: camera / video -> CSV of t, theta, v and quality flags.

    cd detection
    python -m pendulum_vision.run --config config.yaml --out run.csv [--show] [--overlay-video out.mp4]
    python -m pendulum_vision.run --source recording.mp4 --out run.csv

For a take from pendulum_vision.record, <take>_frames.csv next to the video is used
automatically for the frame times (dropped frames stay as gaps, epoch from the camera clock).

Needs the rig calibrated first (python -m pendulum_vision.calibrate_rig pivot / zero).
"""

import argparse
import faulthandler
from collections import deque
import csv
from datetime import datetime, timezone
import math
import os
import subprocess
import time

import cv2
import numpy as np

from . import overlay, windspeed
from .camera import load_frame_times, open_source
from .config import load_config
from .pipeline import PendulumPipeline

COLUMNS = ["t", "epoch_s", "iso", "theta_rad", "theta_deg", "v_ms", "v_filtered_ms", "bob_x_mm", "bob_y_mm",
           "eff_length_mm", "reproj_err_px", "flags"]


def ntp_synchronised():
    """'yes' / 'no' from timedatectl, or 'unknown'."""
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class FrameStats:
    """Per-frame work time, and frames dropped (gaps in the frame timestamps)."""

    def __init__(self, frame_interval):
        self.dt = frame_interval
        self.work, self.init_work = [], []
        self.dropped = self.frames = 0
        self.prev_t = None
        self.win_work, self.win_frames, self.win_dropped, self.win_t0 = [], 0, 0, None

    def add(self, t, work_s, tracking):
        if self.prev_t is not None:
            missed = int(round((t - self.prev_t) / self.dt)) - 1
            if missed > 0:
                self.win_dropped += missed
                if tracking:
                    self.dropped += missed
        self.prev_t = t
        if self.win_t0 is None:
            self.win_t0 = t
        self.win_frames += 1
        self.win_work.append(work_s)
        if tracking:
            self.work.append(work_s)
            self.frames += 1
        else:
            self.init_work.append(work_s)

    def status(self):
        if not self.win_work:
            return "[status] no frames"
        # win_t0 is the last timestamp of the previous window, so frames / span is the rate
        span = self.prev_t - self.win_t0
        fps = self.win_frames / span if span > 0 else float("nan")
        w = np.asarray(self.win_work) * 1e3
        line = (f"[status] camera {fps:6.1f} fps, dropped {self.win_dropped:4d}, "
                f"work mean {w.mean():5.2f} ms max {w.max():6.2f} ms (budget {self.dt * 1e3:.2f} ms)")
        self.win_work, self.win_frames, self.win_dropped, self.win_t0 = [], 0, 0, self.prev_t
        return line

    def summary(self):
        if not self.work:
            return "[timing] no tracking frames"
        w = np.asarray(self.work) * 1e3
        over = np.mean(w > self.dt * 1e3) * 100
        total = self.frames + self.dropped
        s = (f"[timing] tracking: {self.frames} frames, dropped {self.dropped} "
             f"({100 * self.dropped / max(total, 1):.2f}%); work per frame mean {w.mean():.2f} ms, "
             f"p99 {np.percentile(w, 99):.2f} ms, max {w.max():.2f} ms, over budget {over:.1f}%")
        if self.init_work:
            s += f"\n[timing] pose collection frames: mean {np.mean(self.init_work) * 1e3:.1f} ms"
        return s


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
    ap.add_argument("--show", action="store_true", help="live overlay window")
    ap.add_argument("--overlay-video", help="write the overlay to this video file")
    ap.add_argument("--show-fps", type=float, default=15.0,
                    help="overlay rate for --show / --overlay-video (drawing every frame can't keep up with 120 fps)")
    ap.add_argument("--status-every", type=float, default=2.0, help="seconds between status lines (0 = off)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--start-epoch", type=float, default=None,
                    help="file sources without timestamps: Unix time (s) of the first frame, for epoch_s / iso")
    ap.add_argument("--timestamps",
                    help="file sources: per-frame times from pendulum_vision.record (<take>_frames.csv). "
                         "Default: <video>_frames.csv if it exists; 'none' to use frame index / fps")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    g = cfg.geometry
    if g.pivot_xy is None or g.rest_direction is None:
        print("warning: pivot / rest direction not calibrated, theta will be NaN "
              "(run python -m pendulum_vision.calibrate_rig pivot, then zero)")
    src, intr = open_source(cfg, args.source)
    print(f"intrinsics RMS {intr['rms']:.3f} px (at calibration resolution)")
    if getattr(src, "scaler_crop", None) is not None:
        print(f"ScalerCrop {list(src.scaler_crop)} (camera.scaler_crop for processing recordings)")
    if hasattr(src, "sensor_clock_name"):
        print(f"SensorTimestamp clock: {src.sensor_clock_name} (frame -> delivery latency "
              f"{src.capture_latency_s * 1e3:.1f} ms); epoch = sensor time + system clock offset")
        print(f"system clock NTP-synchronised: {ntp_synchronised()}")
    if hasattr(src, "set_frame_times"):
        ts_path = args.timestamps
        if ts_path is None and src.paths is None:
            guess = os.path.splitext(cfg.camera.source)[0] + "_frames.csv"
            ts_path = guess if os.path.exists(guess) else None
        if ts_path and ts_path.lower() != "none":
            gaps = src.set_frame_times(*load_frame_times(ts_path))
            n_ts = len(src.frame_times[0])
            print(f"frame times from {ts_path}: {n_ts} frames, {gaps} dropped frame(s) in the recording")
            if src.cap is not None:
                n_video = int(src.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if n_video > 0 and n_video != n_ts:
                    print(f"warning: video reports {n_video} frames but {ts_path} has {n_ts}")
            if args.start_epoch is not None:
                print("note: --start-epoch ignored, epoch times come from the timestamp file")
        else:
            src.start_epoch = args.start_epoch
            if args.start_epoch is None:
                print("note: file source without --start-epoch or timestamps: epoch_s / iso columns will be empty")
    overlay_every = max(1, int(round(1.0 / (src.frame_interval * args.show_fps))))
    pipe = PendulumPipeline(cfg, src.K, src.D)
    pipe.on_static_pose = print_pose_report

    win = deque(maxlen=max(1, cfg.windspeed.filter_window))
    trail = deque(maxlen=240)
    writer_v = None
    n = 0
    stats = {"theta": [], "L": [], "t0": time.perf_counter()}
    perf = FrameStats(src.frame_interval)
    next_status = time.perf_counter() + args.status_every
    try:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            while True:
                fr = src.read()
                if fr is None:
                    break
                t, frame = fr
                t_work = time.perf_counter()
                m = pipe.process(t, frame)
                v = float(windspeed.speed(m.theta, cfg.windspeed)) if np.isfinite(m.theta) else float("nan")
                if np.isfinite(m.theta):
                    win.append(m.theta)
                    stats["theta"].append(m.theta)
                    stats["L"].append(m.eff_length)
                v_f = float(windspeed.speed(np.mean(win), cfg.windspeed)) if win else float("nan")
                bx, by = (m.bob_xy if m.bob_xy is not None else (float("nan"), float("nan")))
                e = src.epoch(t)
                iso = (datetime.fromtimestamp(e, timezone.utc).isoformat(timespec="milliseconds")
                       if np.isfinite(e) else "")
                w.writerow([f"{t:.6f}", f"{e:.6f}", iso, f"{m.theta:.6f}", f"{math.degrees(m.theta):.4f}", f"{v:.4f}",
                            f"{v_f:.4f}", f"{bx:.3f}", f"{by:.3f}", f"{m.eff_length:.3f}",
                            f"{m.reproj_px:.3f}", "|".join(m.flags)])
                if m.bob_xy is not None:
                    trail.append(m.bob_xy)
                if (args.show or args.overlay_video) and n % overlay_every == 0:
                    img = overlay.draw(frame, m, cfg, src.K, src.D, trail)
                    if args.overlay_video:
                        if writer_v is None:
                            writer_v = cv2.VideoWriter(args.overlay_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                       args.show_fps, (img.shape[1], img.shape[0]))
                        writer_v.write(img)
                    if args.show:
                        cv2.imshow("pendulum", img)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                # Timing covers everything done per frame except waiting for the camera.
                # Pose collection / re-collection frames (full-frame ArUco) are kept separate.
                perf.add(t, time.perf_counter() - t_work,
                         tracking=pipe.ready and not ({"pose_init", "pose_stale", "pose_frozen"} & set(m.flags)))
                if args.status_every and time.perf_counter() >= next_status:
                    next_status += args.status_every
                    print(perf.status(), flush=True)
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
    print(perf.summary())
    if stats["theta"]:
        th = np.degrees(stats["theta"])
        L = np.asarray(stats["L"])
        print(f"theta mean {th.mean():+.3f} deg, std {th.std():.3f} deg; "
              f"effective length mean {L.mean():.2f} mm, std {L.std():.3f} mm")


if __name__ == "__main__":
    main()

"""Live pipeline -> wind speed over serial (UART) at a fixed rate.

    cd detection
    python -m pendulum_vision.run_serial [--port /dev/ttyAMA0] [--baud 115200] [--rate 200]
    python -m pendulum_vision.run_serial --source recording.mp4 --port loop://   # bench test

Each line is "<speed>,<uncertainty>\\n" in m/s, both positive with 3 dp. Uncertainty is a
1-sigma stdev. Speed comes from the theoretical model in models/wind_sensor_model/wind_model.py,
applied to theta averaged over windspeed.filter_window frames. A sender thread writes the latest
estimate every 1/rate s. The camera runs slower than that, so values repeat between frames.
Nothing is sent while there is no valid estimate. No CSV is written.

Uncertainty, combined in quadrature:
  - rig calibration: hypot(pivot_fit_rms_mm, rest_scatter_mm) / eff_length, as an angle sigma
  - live scatter: standard error of the mean of theta over the filter window
  - model: mass / drag-scale sensitivity range of wind_model, treated as a uniform bound
The two angle terms are propagated to speed through the model curve (central difference).
"""

import argparse
from collections import deque
from dataclasses import replace
import faulthandler
import math
import os
import sys
import threading
import time

import numpy as np
import yaml

from .camera import open_source
from .config import load_config
from .pipeline import PendulumPipeline
from .run import FrameStats, print_pose_report

_MODEL_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "..", "..", "models", "wind_sensor_model"))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)
import wind_model  # noqa: E402

SQRT12 = math.sqrt(12.0)   # (high - low) / sqrt(12) = stdev of a uniform distribution on [low, high]


class WindEstimator:
    """Filtered theta -> (speed, 1-sigma) via lookup tables built from wind_model."""

    def __init__(self, model_cfg, window, sigma_cal_rad=0.0, n_points=4000):
        self.mcfg = model_cfg
        self.max_deg = model_cfg.max_calibration_angle_deg
        self.sigma_cal = float(sigma_cal_rad)
        self.win = deque(maxlen=max(2, int(window)))
        # theta here is already measured from the zero-calibrated rest direction
        base = replace(model_cfg, zero_angle_deg=0.0)
        low = replace(base, ball_mass_g=base.sensitivity_mass_range_g[0],
                      drag_coefficient_scale=base.drag_coefficient_scale * base.sensitivity_drag_scale_range[1])
        high = replace(base, ball_mass_g=base.sensitivity_mass_range_g[1],
                       drag_coefficient_scale=base.drag_coefficient_scale * base.sensitivity_drag_scale_range[0])
        # v ~ sqrt(theta) near zero, so tabulate on a grid uniform in sqrt(deg), where v is
        # close to linear: 4000 points interpolate to ~3e-5 m/s of angle_to_speed.
        self.u = np.linspace(0.0, math.sqrt(self.max_deg), int(n_points) + 1)
        self.grid = np.minimum(self.u ** 2, self.max_deg)
        self.v_nom = np.array([wind_model.angle_to_speed(a, base) for a in self.grid])
        self.v_lo = np.array([wind_model.angle_to_speed(a, low) for a in self.grid])
        self.v_hi = np.array([wind_model.angle_to_speed(a, high) for a in self.grid])

    def _v(self, deg, table):
        return float(np.interp(math.sqrt(deg), self.u, table))

    def update(self, theta):
        """Add one frame's theta (rad, NaN if missing). Returns (v, sigma) or None if invalid."""
        if not math.isfinite(theta):
            return None
        self.win.append(theta)
        return self.estimate()

    def estimate(self):
        n = len(self.win)
        if n < 2:
            return None
        w = np.fromiter(self.win, np.float64, n)
        th = abs(float(w.mean()))
        deg = math.degrees(th)
        if deg > self.max_deg:
            return None
        v = self._v(deg, self.v_nom)
        sigma_live = float(w.std(ddof=1)) / math.sqrt(n)
        s_deg = math.degrees(math.hypot(self.sigma_cal, sigma_live))
        # Central difference: dv/dtheta is infinite at theta = 0 (v ~ sqrt(tan theta))
        hi = self._v(min(deg + s_deg, self.max_deg), self.v_nom)
        lo = self._v(max(deg - s_deg, 0.0), self.v_nom)
        sigma_theta_v = (hi - lo) / 2.0
        sigma_model = abs(self._v(deg, self.v_hi) - self._v(deg, self.v_lo)) / SQRT12
        return v, math.hypot(sigma_theta_v, sigma_model)


def format_line(v, sigma):
    return f"{abs(v):.3f},{abs(sigma):.3f}\n".encode("ascii")


def rig_sigma_rad(cfg, model_cfg):
    """Angle sigma from the rig calibration residuals in rig_calibration.yaml."""
    rig = {}
    if os.path.exists(cfg.rig_path):
        with open(cfg.rig_path) as f:
            rig = yaml.safe_load(f) or {}
    missing = [k for k in ("pivot_fit_rms_mm", "rest_scatter_mm") if rig.get(k) is None]
    if missing:
        print(f"warning: {', '.join(missing)} not in {cfg.rig_path}, taken as 0 for the uncertainty")
    L = cfg.geometry.eff_length
    if not L:
        L = 1000.0 * model_cfg.centre_length_m
        print(f"warning: no eff_length from pivot calibration, using model centre length {L:.1f} mm")
    rms = float(rig.get("pivot_fit_rms_mm") or 0.0)
    scatter = float(rig.get("rest_scatter_mm") or 0.0)
    s = math.hypot(rms, scatter) / float(L)
    print(f"rig calibration: pivot RMS {rms:.3f} mm, rest scatter {scatter:.3f} mm, "
          f"length {float(L):.1f} mm -> angle sigma {math.degrees(s):.3f} deg")
    return s


class SerialSender(threading.Thread):
    """Writes the latest (v, sigma) every 1/rate s; skips ticks with no fresh estimate."""

    def __init__(self, port, rate, max_age_s=0.05):
        super().__init__(daemon=True)
        self.port = port
        self.period = 1.0 / rate
        self.max_age = max_age_s
        self.latest = None          # (v, sigma, perf_counter time); replaced atomically
        self.stop_evt = threading.Event()
        self.sent = self.skipped = self.errors = 0

    def publish(self, est):
        self.latest = None if est is None else (est[0], est[1], time.perf_counter())

    def run(self):
        nxt = time.perf_counter()
        while not self.stop_evt.is_set():
            nxt += self.period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -self.period:
                nxt = time.perf_counter()     # fell behind: resync rather than burst
            cur = self.latest
            if cur is None or time.perf_counter() - cur[2] > self.max_age:
                self.skipped += 1
                continue
            try:
                self.port.write(format_line(cur[0], cur[1]))
                self.sent += 1
            except Exception:
                self.errors += 1

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=1.0)


def main(argv=None):
    faulthandler.enable()   # print the Python stack if OpenCV / libcamera segfaults
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="override camera.source (picamera, video file or image glob)")
    ap.add_argument("--model-config", default=None, help="wind_model config.json (default: the one beside it)")
    ap.add_argument("--port", default="/dev/ttyAMA0", help="serial device or pyserial URL (e.g. loop://)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--rate", type=float, default=200.0, help="serial output rate, Hz")
    ap.add_argument("--max-age", type=float, default=0.05,
                    help="stop sending if the last valid estimate is older than this (s)")
    ap.add_argument("--status-every", type=float, default=2.0, help="seconds between status lines (0 = off)")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args(argv)

    import serial   # pyserial; only needed here

    cfg = load_config(args.config)
    g = cfg.geometry
    if g.pivot_xy is None or g.rest_direction is None:
        print("warning: pivot / rest direction not calibrated, theta will be NaN and nothing will be sent "
              "(run python -m pendulum_vision.calibrate_rig pivot, then zero)")
    mcfg = wind_model.load_config(args.model_config)
    t_build = time.perf_counter()
    est = WindEstimator(mcfg, cfg.windspeed.filter_window, rig_sigma_rad(cfg, mcfg))
    print(f"wind_model tables: {len(est.grid)} points to {est.max_deg:g} deg "
          f"({time.perf_counter() - t_build:.1f} s); filter window {est.win.maxlen} frames")

    # Blocking write bounded by one period: a full TX buffer costs a tick, not the loop
    port = serial.serial_for_url(args.port, args.baud, write_timeout=1.0 / args.rate)
    print(f"serial {args.port} @ {args.baud} baud, {args.rate:g} Hz")
    src, intr = open_source(cfg, args.source)
    print(f"intrinsics RMS {intr['rms']:.3f} px (at calibration resolution)")
    pipe = PendulumPipeline(cfg, src.K, src.D)
    pipe.on_static_pose = print_pose_report

    sender = SerialSender(port, args.rate, args.max_age)
    perf = FrameStats(src.frame_interval)
    n = 0
    t0 = time.perf_counter()
    next_status = t0 + args.status_every
    last_sent, last_t = 0, t0
    sender.start()
    try:
        while True:
            fr = src.read()
            if fr is None:
                break
            t, frame = fr
            t_work = time.perf_counter()
            m = pipe.process(t, frame)
            cur = est.update(m.theta)
            sender.publish(cur)
            perf.add(t, time.perf_counter() - t_work,
                     tracking=pipe.ready and not ({"pose_init", "pose_stale", "pose_frozen"} & set(m.flags)))
            now = time.perf_counter()
            if args.status_every and now >= next_status:
                next_status += args.status_every
                hz = (sender.sent - last_sent) / max(now - last_t, 1e-9)
                last_sent, last_t = sender.sent, now
                val = f"{cur[0]:.3f} +- {cur[1]:.3f} m/s" if cur else "no estimate"
                print(f"{perf.status()} | serial {hz:6.1f} Hz, errors {sender.errors} | {val}", flush=True)
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        sender.stop()
        port.close()
        src.close()

    dt = time.perf_counter() - t0
    print(f"{n} frames in {dt:.1f} s ({n / max(dt, 1e-9):.1f} fps); serial: {sender.sent} lines sent, "
          f"{sender.skipped} ticks skipped, {sender.errors} write errors")
    print(perf.summary())


if __name__ == "__main__":
    main()

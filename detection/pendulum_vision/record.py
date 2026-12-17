"""Fallback recorder: start/stop 120 fps takes for offline processing.

For when live calibration / tracking fails in the tunnel slot: record now, run the
pipeline on the videos later. The camera is started once and keeps running between
takes, so exposure and white balance stay the same for every take.

    cd detection
    python -m pendulum_vision.record --out-dir recordings

Controls:
    Enter               start a take / stop the current take. Type a note before Enter
                        to label the take (e.g. "5 m/s fan 30%"); stored in takes.csv.
    q + Enter           stop the current take (if any) and quit
    kill -USR1 <pid>    start / stop from another shell (the pid is printed at start)
    Ctrl+C, kill <pid>  stop the current take cleanly and quit

Per take, in --out-dir:
    takeNN_<UTC time>.mp4           H.264 video, frame pts = camera SensorTimestamp
    takeNN_<UTC time>_sensor.csv    every frame the camera delivered during the take,
                                    written as it records (survives a crash)
    takeNN_<UTC time>_frames.csv    one row per frame IN THE MP4: sensor time and Unix epoch,
                                    for aligning with the tunnel logger (needs ffprobe)
    takeNN_<UTC time>_meta.json     camera settings, ScalerCrop, clock info, frame counts
    takes.csv                       one line per take: file, note, start/stop time, frames

Processing a take later (on any machine):
    set camera.scaler_crop in config.yaml to the value printed / stored in _meta.json, then
    python -m pendulum_vision.run --source recordings/takeNN_....mp4 --out takeNN.csv
    (run.py picks up takeNN_..._frames.csv next to the video for the frame times; keep them together.
    Without it, add --start-epoch <start_epoch from _meta.json>.)
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np

from .camera import EpochClock
from .config import load_config


def iso(epoch_s):
    return datetime.fromtimestamp(epoch_s, timezone.utc).isoformat(timespec="milliseconds")


def ntp_synchronised():
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def identify_sensor_clock(picam2):
    """(clock id, name): the Linux clock SensorTimestamp is on (same test as PiCameraSource)."""
    ts = picam2.capture_metadata().get("SensorTimestamp")
    now = {"CLOCK_BOOTTIME": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
           "CLOCK_MONOTONIC": time.clock_gettime_ns(time.CLOCK_MONOTONIC)}
    if ts is not None:
        for name in ("CLOCK_BOOTTIME", "CLOCK_MONOTONIC"):
            if 0 <= now[name] - ts < 1_000_000_000:
                return getattr(time, name), name
    print("warning: could not identify the SensorTimestamp clock; assuming CLOCK_BOOTTIME "
          "(epoch times may be wrong)")
    return time.CLOCK_BOOTTIME, "unknown (assumed CLOCK_BOOTTIME)"


def mp4_pts_s(path):
    """Presentation times (s) of the video frames in `path`, sorted, or None without ffprobe."""
    if shutil.which("ffprobe") is None:
        return None
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=300)
    vals = [float(v) for v in out.stdout.split() if v.strip() not in ("", "N/A")]
    return np.sort(np.asarray(vals)) if vals else None


def align(pts_s, sensor_ns, tol_ns=2_000_000):
    """Match each mp4 frame to a camera frame.

    The encoder stamps frames with the SensorTimestamp relative to its first frame, so
    pts differences equal sensor-time differences. The sidecar log can start a few frames
    before the encoder does, so try each early log row as the mp4's first frame and keep
    the one that matches the most frames. Returns (sensor_ns per mp4 frame, matched mask).
    """
    rel_ns = np.round((pts_s - pts_s[0]) * 1e9).astype(np.int64)
    best = None
    for j in range(min(len(sensor_ns), 300)):
        pred = sensor_ns[j] + rel_ns
        k = np.clip(np.searchsorted(sensor_ns, pred), 1, len(sensor_ns) - 1)
        near = np.where(np.abs(sensor_ns[k - 1] - pred) < np.abs(sensor_ns[k] - pred), k - 1, k)
        ok = np.abs(sensor_ns[near] - pred) < tol_ns
        if best is None or ok.sum() > best[0]:
            best = (ok.sum(), np.where(ok, sensor_ns[near], pred), ok)
            if best[0] == len(pts_s):
                break
    return best[1], best[2]


class Recorder:
    def __init__(self, args, cfg):
        from picamera2 import Picamera2  # Pi only
        self.args = args
        self.fps = float(cfg.camera.fps)
        self.size = args.size
        self.picam2 = Picamera2()
        frame_us = int(round(1e6 / self.fps))
        controls = {"FrameDurationLimits": (frame_us, frame_us)}
        controls.update(cfg.camera.controls)
        # Same sensor mode as the live pipeline (1332x990, 10 bit). The Pi 5 encodes H.264 on
        # the CPU and can't keep up with 120 fps at 1332x990, so the video is scaled down
        # (888x660 = 2/3, same field of view). Height must be a multiple of 4 for YUV420.
        config = self.picam2.create_video_configuration(
            main={"size": self.size, "format": "YUV420"},
            sensor={"output_size": tuple(cfg.camera.resolution), "bit_depth": 10},
            controls=controls)
        self.picam2.configure(config)
        self.sensor_mode = self.picam2.camera_configuration()["sensor"]
        # YUV video is untagged in the mp4, so decoders guess range / matrix: keep what the ISP used
        self.colour_space = str(self.picam2.camera_configuration().get("colour_space"))
        self.picam2.pre_callback = self._on_request
        self.take = None                # the take being recorded; read by the camera thread
        self.picam2.start()

        time.sleep(1.0)                 # let AE / AWB settle
        if args.lock_exposure:
            self.picam2.set_controls({"AeEnable": False, "AwbEnable": False})
            time.sleep(0.2)
        md = self.picam2.capture_metadata()
        self.scaler_crop = list(md.get("ScalerCrop", []))
        self.locked = {k: md.get(k) for k in ("ExposureTime", "AnalogueGain", "DigitalGain",
                                              "ColourGains", "FrameDuration", "Lux")}
        self.sensor_clock, self.sensor_clock_name = identify_sensor_clock(self.picam2)
        self.epoch_clock = EpochClock(self.sensor_clock)
        self.n_takes = len([f for f in os.listdir(args.out_dir) if f.endswith("_meta.json")])

    # ---- camera thread ----
    def _on_request(self, request):
        take = self.take
        if take is None:
            return
        md = request.get_metadata()
        ts = md.get("SensorTimestamp")
        if ts is None:
            ts = time.clock_gettime_ns(self.sensor_clock)
        e = self.epoch_clock.to_epoch(ts * 1e-9)
        take["f"].write(f"{take['n']},{ts},{e:.6f},{md.get('ExposureTime', '')},"
                        f"{md.get('AnalogueGain', float('nan')):.3f}\n")
        if take["prev"] is not None and ts - take["prev"] > 1.5e9 / self.fps:
            take["gaps"] += int(round((ts - take["prev"]) * self.fps * 1e-9)) - 1
        take["prev"] = ts
        take["n"] += 1
        if take["first_epoch"] is None:
            take["first_epoch"] = e
        take["last_epoch"] = e

    # ---- main thread ----
    def start_take(self, note):
        from picamera2.encoders import H264Encoder
        from picamera2.outputs import PyavOutput
        self.n_takes += 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = os.path.join(self.args.out_dir, f"take{self.n_takes:02d}_{stamp}")
        f = open(stem + "_sensor.csv", "w", buffering=1 << 16)
        f.write("row,sensor_ns,epoch_s,exposure_us,analogue_gain\n")
        take = {"stem": stem, "note": note, "f": f, "n": 0, "gaps": 0, "prev": None,
                "first_epoch": None, "last_epoch": None, "t0": time.monotonic()}
        # A new encoder per take: it stamps pts relative to its own first frame.
        take["encoder"] = H264Encoder(bitrate=int(self.args.bitrate * 1e6), framerate=int(round(self.fps)))
        self.take = take
        self.picam2.start_encoder(take["encoder"], PyavOutput(stem + ".mp4"))
        print(f"\n● REC take {self.n_takes:02d}  {os.path.basename(stem)}.mp4"
              + (f"  [{note}]" if note else "") + "   (Enter = stop)", flush=True)

    def stop_take(self):
        take = self.take
        self.picam2.stop_encoder(take["encoder"])
        self.take = None
        time.sleep(0.05)                # let a callback already running finish
        take["f"].close()
        dur = time.monotonic() - take["t0"]
        print(f"■ stopped after {dur:.1f} s: {take['n']} camera frames, {take['gaps']} dropped by camera",
              flush=True)
        self._finish(take, dur)

    def status(self):
        t = self.take
        if t is None or t["n"] < 2:
            return
        dur = time.monotonic() - t["t0"]
        print(f"  [rec] {dur:6.1f} s  {t['n']} frames ({t['n'] / dur:5.1f} fps)  camera drops {t['gaps']}",
              flush=True)

    def _finish(self, take, dur):
        stem = take["stem"]
        sensor = np.loadtxt(stem + "_sensor.csv", delimiter=",", skiprows=1, dtype=np.int64,
                            usecols=1, ndmin=1)
        epoch = np.loadtxt(stem + "_sensor.csv", delimiter=",", skiprows=1, usecols=2, ndmin=1)
        pts = None
        try:
            pts = mp4_pts_s(stem + ".mp4")
        except Exception as e:
            print(f"  warning: ffprobe failed ({e})")
        start_epoch, mp4_frames, matched = take["first_epoch"], None, None
        if pts is not None and len(sensor) >= 2:
            sens, ok = align(pts, sensor)
            # epoch per mp4 frame: from the sidecar row it matched (which used the live
            # clock offset), else sensor time + the offset of the nearest row
            idx = np.clip(np.searchsorted(sensor, sens), 0, len(sensor) - 1)
            ep = sens * 1e-9 + (epoch[idx] - sensor[idx] * 1e-9)
            with open(stem + "_frames.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "pts_s", "sensor_ns", "epoch_s", "iso", "matched"])
                for i in range(len(pts)):
                    w.writerow([i, f"{pts[i]:.6f}", int(sens[i]), f"{ep[i]:.6f}", iso(ep[i]), int(ok[i])])
            start_epoch, mp4_frames, matched = float(ep[0]), len(pts), int(ok.sum())
            lost = len(sensor) - mp4_frames
            print(f"  mp4: {mp4_frames} frames ({mp4_frames / dur:.1f} fps), matched to camera "
                  f"timestamps {matched}/{mp4_frames}; camera frames not in the mp4: {lost}")
            if lost > max(5, 0.01 * len(sensor)):
                print("  warning: the encoder is dropping frames - use a smaller --size or --bitrate")
        elif pts is None:
            print("  note: ffprobe not found - no _frames.csv; start_epoch is the first camera frame "
                  "logged (may be a few frames before the mp4's first frame)")
        meta = {
            "video": os.path.basename(stem) + ".mp4",
            "note": take["note"],
            "start_epoch": start_epoch,
            "start_iso": iso(start_epoch) if start_epoch else None,
            "stop_iso": iso(take["last_epoch"]) if take["last_epoch"] else None,
            "duration_s": round(dur, 3),
            "camera_frames": len(sensor),
            "camera_dropped": take["gaps"],
            "mp4_frames": mp4_frames,
            "mp4_frames_matched": matched,
            "fps": self.fps,
            "video_size": list(self.size),
            "sensor_mode": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.sensor_mode.items()},
            "scaler_crop": self.scaler_crop,
            "colour_space": self.colour_space,
            "bitrate_mbps": self.args.bitrate,
            "lock_exposure": self.args.lock_exposure,
            "camera_state": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.locked.items()},
            "sensor_clock": self.sensor_clock_name,
            "ntp_synchronised": ntp_synchronised(),
            "host": socket.gethostname(),
        }
        with open(stem + "_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log = os.path.join(self.args.out_dir, "takes.csv")
        new = not os.path.exists(log)
        with open(log, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["video", "note", "start_iso", "stop_iso", "start_epoch", "duration_s",
                            "camera_frames", "camera_dropped", "mp4_frames"])
            w.writerow([meta["video"], take["note"], meta["start_iso"], meta["stop_iso"],
                        f"{start_epoch:.6f}" if start_epoch else "", meta["duration_s"],
                        len(sensor), take["gaps"], mp4_frames if mp4_frames is not None else ""])
        if mp4_frames is not None:
            print(f"  offline: python -m pendulum_vision.run --source {stem}.mp4 "
                  f"--out {os.path.basename(stem)}.csv")
        elif start_epoch:
            print(f"  offline: python -m pendulum_vision.run --source {stem}.mp4 "
                  f"--start-epoch {start_epoch:.6f} --out {os.path.basename(stem)}.csv")

    def close(self):
        if self.take is not None:
            self.stop_take()
        self.picam2.stop()


def parse_size(s):
    w, h = (int(v) for v in s.lower().split("x"))
    if h % 4:
        raise argparse.ArgumentTypeError("height must be a multiple of 4 (YUV420 colours shift otherwise)")
    return w, h


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml", help="camera fps / controls / sensor mode come from here")
    ap.add_argument("--out-dir", default="recordings")
    ap.add_argument("--size", type=parse_size, default=(888, 660),
                    help="video size WxH (default 888x660; try 592x440 if the encoder drops frames)")
    ap.add_argument("--bitrate", type=float, default=20.0,
                    help="H.264 bitrate in Mbit/s (default 20; higher keeps marker corners sharper)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="auto-stop each take after this many seconds (0 = until Enter / signal)")
    ap.add_argument("--lock-exposure", action="store_true",
                    help="settle AE/AWB for 1 s, then freeze them (as in the 120 fps test script). Default: "
                         "same as the live pipeline - config camera.controls, auto for anything not set there")
    ap.add_argument("--status-every", type=float, default=5.0, help="seconds between [rec] lines (0 = off)")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = load_config(args.config)
    events = queue.Queue()

    # Signals only queue an event; the main loop does the camera work.
    signal.signal(signal.SIGUSR1, lambda *_: events.put(("toggle", "")))
    signal.signal(signal.SIGTERM, lambda *_: events.put(("quit", "")))
    signal.signal(signal.SIGINT, lambda *_: events.put(("quit", "")))

    def stdin_reader():
        for line in sys.stdin:
            line = line.strip()
            events.put(("quit", "") if line.lower() in ("q", "quit", "exit") else ("toggle", line))
        # EOF (e.g. run under nohup): keep going, signals still work

    rec = Recorder(args, cfg)
    try:
        free_gb = shutil.disk_usage(args.out_dir).free / 1e9
        mb_per_min = args.bitrate * 60 / 8
        print(f"sensor mode {rec.sensor_mode}, video {args.size[0]}x{args.size[1]} @ {rec.fps:g} fps, "
              f"{args.bitrate:g} Mbit/s (~{mb_per_min:.0f} MB/min, {free_gb:.1f} GB free "
              f"= ~{free_gb * 1e3 / mb_per_min:.0f} min)")
        print(f"colour space {rec.colour_space} (not tagged in the mp4)")
        print(f"ScalerCrop {rec.scaler_crop}  -> set camera.scaler_crop to this for offline processing")
        print(f"exposure {'locked' if args.lock_exposure else 'as live pipeline'}: {rec.locked}")
        print(f"SensorTimestamp clock {rec.sensor_clock_name}; system clock NTP-synchronised: {ntp_synchronised()}")
        print(f"pid {os.getpid()}: Enter (optionally type a note first) = start/stop, q = quit, "
              f"kill -USR1 {os.getpid()} = start/stop, Ctrl+C = stop and quit")
        print("ready.", flush=True)
        threading.Thread(target=stdin_reader, daemon=True).start()

        next_status = time.monotonic() + args.status_every
        while True:
            try:
                kind, note = events.get(timeout=0.2)
            except queue.Empty:
                kind = None
            if kind == "quit":
                break
            if kind == "toggle":
                if rec.take is None:
                    rec.start_take(note)
                    next_status = time.monotonic() + args.status_every
                else:
                    rec.stop_take()
                    print("ready.", flush=True)
            if rec.take is not None:
                now = time.monotonic()
                if args.duration and now - rec.take["t0"] >= args.duration:
                    rec.stop_take()
                    print("ready.", flush=True)
                elif args.status_every and now >= next_status:
                    next_status += args.status_every
                    rec.status()
    finally:
        rec.close()
        print("camera stopped.")


if __name__ == "__main__":
    main()

"""Intrinsics loading (with sensor-crop adjustment) and frame sources."""

import csv
import glob
import time

import cv2
import numpy as np


def clock_offset_ns(clock, samples=7):
    """CLOCK_REALTIME minus `clock`, in ns, from the tightest of several back-to-back readings."""
    best = None
    for _ in range(samples):
        a = time.clock_gettime_ns(time.CLOCK_REALTIME)
        b = time.clock_gettime_ns(clock)
        c = time.clock_gettime_ns(time.CLOCK_REALTIME)
        if best is None or c - a < best[0]:
            best = (c - a, (a + c) // 2 - b)
    return best[1]


class EpochClock:
    """Converts seconds on a Linux clock (e.g. CLOCK_BOOTTIME) to Unix epoch seconds.

    The offset to the system (wall) clock is re-measured every `refresh_s`, so
    NTP corrections to the system clock during a run are followed.
    """

    def __init__(self, clock, refresh_s=1.0):
        self.clock = clock
        self.refresh_s = refresh_s
        self._next = 0.0
        self.offset_s = 0.0
        self.to_epoch(0.0)

    def to_epoch(self, t_s):
        now = time.monotonic()
        if now >= self._next:
            self.offset_s = clock_offset_ns(self.clock) * 1e-9
            self._next = now + self.refresh_s
        return t_s + self.offset_s


def load_intrinsics(path):
    """Returns dict(K, D, image_size (w, h), rms) from the calibration .npz (fisheye model)."""
    c = np.load(path)
    model = str(c["model"]) if "model" in c.files else "fisheye"
    if model != "fisheye":
        raise ValueError(f"{path}: expected a fisheye calibration, got {model!r}")
    return {
        "K": c["K"].astype(np.float64),
        "D": c["D"].astype(np.float64).reshape(4, 1),
        "image_size": tuple(int(v) for v in c["image_size"]) if "image_size" in c.files else None,
        "rms": float(c["rms"]) if "rms" in c.files else float("nan"),
    }


def crop_intrinsics(K, scaler_crop, out_size):
    """K for frames that are `scaler_crop` (x0, y0, w, h, full-sensor px) scaled to out_size (w, h)."""
    x0, y0, w, h = scaler_crop
    sx, sy = out_size[0] / w, out_size[1] / h
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] - x0) * sx
    K2[1, 2] = (K[1, 2] - y0) * sy
    return K2


class PiCameraSource:
    """Picamera2 at the configured (120 fps-capable) sensor mode. read() -> (t_s, BGR frame)."""

    def __init__(self, cam_cfg, intr):
        from picamera2 import Picamera2  # Pi only
        size = tuple(cam_cfg.resolution)
        self.picam2 = Picamera2()
        # The video configuration defaults to FrameDurationLimits (33333, 33333), i.e. 30 fps,
        # so the frame duration must be set explicitly. Auto exposure stays within it.
        frame_us = int(round(1e6 / cam_cfg.fps))
        controls = {"FrameDurationLimits": (frame_us, frame_us)}
        controls.update(cam_cfg.controls)
        config = self.picam2.create_video_configuration(
            main={"size": size, "format": "RGB888"},   # RGB888 is BGR byte order, as OpenCV expects
            sensor={"output_size": size, "bit_depth": 10},
            buffer_count=6,
            controls=controls,
        )
        self.picam2.configure(config)
        self.frame_interval = frame_us * 1e-6
        self.picam2.start()
        time.sleep(0.5)
        crop = cam_cfg.scaler_crop or tuple(self.picam2.capture_metadata()["ScalerCrop"])
        self.scaler_crop = crop
        self.K = crop_intrinsics(intr["K"], crop, size)
        self.D = intr["D"]
        self.sensor_clock, self.sensor_clock_name, self.capture_latency_s = self._identify_clock()
        self.epoch_clock = EpochClock(self.sensor_clock)

    def _identify_clock(self):
        """Which Linux clock SensorTimestamp is on: the one it lags by a small positive amount.

        libcamera documents CLOCK_BOOTTIME; the kernel's V4L2 timestamps are
        CLOCK_MONOTONIC. They only differ by time spent suspended.
        """
        md = self.picam2.capture_metadata()
        ts = md.get("SensorTimestamp")
        now = {"CLOCK_BOOTTIME": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
               "CLOCK_MONOTONIC": time.clock_gettime_ns(time.CLOCK_MONOTONIC)}
        if ts is None:
            print("warning: no SensorTimestamp in metadata; using CLOCK_BOOTTIME at capture time")
            return time.CLOCK_BOOTTIME, "CLOCK_BOOTTIME (capture time)", float("nan")
        for name in ("CLOCK_BOOTTIME", "CLOCK_MONOTONIC"):
            lag = now[name] - ts
            if 0 <= lag < 1_000_000_000:
                return getattr(time, name), name, lag * 1e-9
        print(f"warning: SensorTimestamp {ts} matches neither CLOCK_BOOTTIME ({now['CLOCK_BOOTTIME']}) "
              f"nor CLOCK_MONOTONIC ({now['CLOCK_MONOTONIC']}); epoch times will be wrong")
        return time.CLOCK_BOOTTIME, "unknown (assumed CLOCK_BOOTTIME)", float("nan")

    def read(self):
        req = self.picam2.capture_request()
        try:
            frame = req.make_array("main")
            ts = req.get_metadata().get("SensorTimestamp")
            if ts is None:
                ts = time.clock_gettime_ns(self.sensor_clock)
            t = ts * 1e-9
        finally:
            req.release()
        return t, frame

    def epoch(self, t):
        """Frame time (sensor clock, s) -> Unix epoch seconds."""
        return self.epoch_clock.to_epoch(t)

    def close(self):
        m = self.picam2.capture_metadata()
        print("Exposure",m["ExposureTime"], "Gain",m["AnalogueGain"], "ColourGains",m["ColourGains"])
        self.picam2.stop()


def load_frame_times(path):
    """(t_s, epoch_s) arrays, one per video frame, from record.py's <take>_frames.csv.

    t_s is the camera's SensorTimestamp in seconds (the same clock as a live run), so
    frames the camera or encoder dropped show up as gaps instead of shifting every later time.
    """
    t, e = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t.append(int(row["sensor_ns"]) * 1e-9)
            e.append(float(row["epoch_s"]))
    if not t:
        raise ValueError(f"{path}: no frames")
    return np.asarray(t), np.asarray(e)


class FileSource:
    """A video file or an image glob. Needs camera.scaler_crop unless frames are full-sensor."""

    def __init__(self, cam_cfg, intr, fps=None):
        src = cam_cfg.source
        self.paths = sorted(glob.glob(src)) if any(ch in src for ch in "*?[") else None
        if self.paths is not None:
            if not self.paths:
                raise FileNotFoundError(f"no files match {src!r}")
            self.cap, self.fps = None, fps or 120.0
            first = cv2.imread(self.paths[0])
            size = (first.shape[1], first.shape[0])
        else:
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise FileNotFoundError(src)
            self.fps = fps or self.cap.get(cv2.CAP_PROP_FPS) or 120.0
            size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if cam_cfg.scaler_crop is not None:
            self.K = crop_intrinsics(intr["K"], cam_cfg.scaler_crop, size)
        elif intr["image_size"] is not None and tuple(size) != tuple(intr["image_size"]):
            raise ValueError(f"frames are {size} but the calibration is {intr['image_size']}: "
                             "set camera.scaler_crop to the ScalerCrop the frames were recorded with")
        else:
            self.K = intr["K"]
        self.D = intr["D"]
        self.frame_interval = 1.0 / self.fps
        self.start_epoch = None      # set to the recording's start (Unix s) to get epoch times
        self.frame_times = None      # (t_s, epoch_s) per frame: set_frame_times()
        self._epoch_offset = float("nan")
        self._extrapolated = 0
        self.i = 0

    def set_frame_times(self, t_s, epoch_s):
        """Use recorded per-frame times (load_frame_times) instead of i / fps and start_epoch."""
        self.frame_times = (np.asarray(t_s, dtype=np.float64), np.asarray(epoch_s, dtype=np.float64))
        d = np.diff(self.frame_times[0])
        if len(d):
            self.frame_interval = float(np.median(d))
        return int(np.sum(np.round(d / self.frame_interval) - 1)) if len(d) else 0

    def read(self):
        if self.paths is not None:
            if self.i >= len(self.paths):
                return None
            frame = cv2.imread(self.paths[self.i])
        else:
            ok, frame = self.cap.read()
            if not ok:
                return None
        if self.frame_times is not None:
            ts, es = self.frame_times
            if self.i < len(ts):
                t, self._epoch_offset = ts[self.i], es[self.i] - ts[self.i]
            else:            # video has more frames than the timestamp file: continue at the frame rate
                if self._extrapolated == 0:
                    print(f"warning: video has more frames than the timestamp file ({len(ts)}); "
                          "extrapolating times at the frame rate")
                self._extrapolated += 1
                t = ts[-1] + (self.i - len(ts) + 1) * self.frame_interval
                self._epoch_offset = es[-1] - ts[-1]
        else:
            t = self.i / self.fps
        self.i += 1
        return t, frame

    def epoch(self, t):
        if self.frame_times is not None:
            return t + self._epoch_offset
        return self.start_epoch + t if self.start_epoch is not None else float("nan")

    def close(self):
        if self.cap is not None:
            self.cap.release()


def open_source(cfg, source=None):
    intr = load_intrinsics(cfg.resolve(cfg.camera.calibration_file))
    if source is not None:
        cfg.camera.source = source
    if cfg.camera.source == "picamera":
        return PiCameraSource(cfg.camera, intr), intr
    return FileSource(cfg.camera, intr), intr

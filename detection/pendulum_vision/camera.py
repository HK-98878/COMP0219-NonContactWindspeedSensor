"""Intrinsics loading (with sensor-crop adjustment) and frame sources."""

import glob
import time

import cv2
import numpy as np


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

    def read(self):
        req = self.picam2.capture_request()
        try:
            frame = req.make_array("main")
            t = req.get_metadata().get("SensorTimestamp", time.monotonic_ns()) * 1e-9
        finally:
            req.release()
        return t, frame

    def close(self):
        self.picam2.stop()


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
        self.i = 0

    def read(self):
        if self.paths is not None:
            if self.i >= len(self.paths):
                return None
            frame = cv2.imread(self.paths[self.i])
        else:
            ok, frame = self.cap.read()
            if not ok:
                return None
        t = self.i / self.fps
        self.i += 1
        return t, frame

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

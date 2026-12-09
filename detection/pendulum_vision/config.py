"""Load and validate config.yaml (+ rig_calibration.yaml written by calibrate_rig)."""

from dataclasses import dataclass, field
import os

import numpy as np
import yaml


@dataclass
class CameraCfg:
    calibration_file: str
    resolution: tuple = (1332, 990)       # (w, h) of the frames processed
    scaler_crop: tuple | None = None      # (x0, y0, w, h) full-sensor crop; None = ask picamera2 / full sensor
    source: str = "picamera"              # "picamera", a video file path, or an image glob
    fps: float = 120.0                    # picamera frame rate (sets FrameDurationLimits)
    controls: dict = field(default_factory=dict)  # passed to picamera2.set_controls


@dataclass
class ArucoCfg:
    dictionary: str = "DICT_4X4_50"
    detect_inverted: bool = False
    corner_refinement: str = "subpix"     # none | subpix | contour | apriltag
    marker_border_bits: int = 1


@dataclass
class MarkerCfg:
    id: int
    side: float
    top_left: tuple


@dataclass
class GeometryCfg:
    z_swing: float
    z_bob: float
    angle_sign: int = 1                   # +1 if board +X points downwind
    pivot_xy: tuple | None = None         # from pivot calibration
    eff_length: float | None = None       # from pivot calibration
    rest_direction: tuple | None = None   # from zero calibration
    expected_pivot_xy: tuple | None = None  # optional sanity check for pivot calibration


@dataclass
class PoseCfg:
    mode: str = "static"                  # static | dynamic
    static_frames: int = 120
    max_reproj_error_px: float = 0.6
    min_markers: int = 2
    ambiguity_ratio: float = 1.1          # flag if 2nd IPPE solution error < ratio * best
    recheck_interval_s: float = 5.0       # static: re-detect board this often (0 = never)
    moved_threshold_px: float = 2.0       # static: corner reprojection RMS that means "camera moved"
    dynamic_window: int = 15              # dynamic: frames in the smoothing window


@dataclass
class BobCfg:
    method: str = "sphere"                # sphere (orange ball via BallTracker)
    hsv_ranges: list = field(default_factory=lambda: [[[15, 120, 120], [80, 255, 255]]])
    r_min_px: float = 4.0
    r_max_px: float | None = None
    radius_mm: float | None = None        # optional: sphere radius, for a distance check
    outline_samples: int = 24


@dataclass
class WindspeedCfg:
    model: str = "empirical"              # empirical | physical
    coeffs: list | None = None            # empirical: v = polyval(coeffs, sqrt(tan|theta|))
    mass_kg: float | None = None          # physical model parameters
    cd: float | None = None
    area_m2: float | None = None
    rho: float = 1.204
    filter_window: int = 60               # frames averaged for the filtered outputs


@dataclass
class Config:
    camera: CameraCfg
    aruco: ArucoCfg
    markers: list
    geometry: GeometryCfg
    pose: PoseCfg
    bob: BobCfg
    windspeed: WindspeedCfg
    path: str = ""
    rig_path: str = ""

    def resolve(self, p):
        """Paths in the config are relative to the config file."""
        return p if os.path.isabs(p) else os.path.join(os.path.dirname(self.path), p)


def _tuple(v):
    return None if v is None else tuple(float(x) for x in v)


def load_config(path, rig_path=None):
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    cam = raw.get("camera", {})
    camera = CameraCfg(
        calibration_file=cam["calibration_file"],
        resolution=tuple(int(x) for x in cam.get("resolution", (1332, 990))),
        scaler_crop=None if cam.get("scaler_crop") is None else tuple(int(x) for x in cam["scaler_crop"]),
        source=str(cam.get("source", "picamera")),
        fps=float(cam.get("fps", 120.0)),
        controls=dict(cam.get("controls") or {}),
    )
    aruco = ArucoCfg(**(raw.get("aruco") or {}))
    markers = [MarkerCfg(int(m["id"]), float(m["side"]), _tuple(m["top_left"]))
               for m in raw["board"]["markers"]]
    g = raw["geometry"]
    geometry = GeometryCfg(
        z_swing=float(g["z_swing"]), z_bob=float(g.get("z_bob", g["z_swing"])),
        angle_sign=int(g.get("angle_sign", 1)),
        pivot_xy=_tuple(g.get("pivot_xy")), eff_length=g.get("eff_length"),
        rest_direction=_tuple(g.get("rest_direction")),
        expected_pivot_xy=_tuple(g.get("expected_pivot_xy")),
    )
    pose = PoseCfg(**(raw.get("pose") or {}))
    bob = BobCfg(**(raw.get("bob") or {}))
    windspeed = WindspeedCfg(**(raw.get("windspeed") or {}))
    cfg = Config(camera, aruco, markers, geometry, pose, bob, windspeed, path=os.path.abspath(path))

    # Rig calibration results live in their own file so config.yaml (and its
    # comments) is never rewritten. Values there override config.yaml.
    cfg.rig_path = rig_path or os.path.join(os.path.dirname(cfg.path), "rig_calibration.yaml")
    if os.path.exists(cfg.rig_path):
        with open(cfg.rig_path) as f:
            rig = yaml.safe_load(f) or {}
        for k in ("pivot_xy", "rest_direction"):
            if rig.get(k) is not None:
                setattr(geometry, k, _tuple(rig[k]))
        if rig.get("eff_length") is not None:
            geometry.eff_length = float(rig["eff_length"])
        if rig.get("windspeed_coeffs") is not None:
            windspeed.coeffs = list(rig["windspeed_coeffs"])
    validate(cfg)
    return cfg


def validate(cfg):
    ids = [m.id for m in cfg.markers]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate marker ids in board config: {ids}")
    if len(ids) < 2:
        raise ValueError("board needs at least 2 markers")
    if cfg.pose.mode not in ("static", "dynamic"):
        raise ValueError(f"pose.mode must be static or dynamic, not {cfg.pose.mode!r}")
    if cfg.geometry.angle_sign not in (1, -1):
        raise ValueError("geometry.angle_sign must be +1 or -1")
    if cfg.geometry.rest_direction is not None:
        r = np.asarray(cfg.geometry.rest_direction)
        if abs(np.linalg.norm(r) - 1.0) > 1e-3:
            raise ValueError("geometry.rest_direction must be a unit vector")


def save_rig(cfg, **values):
    """Merge values into rig_calibration.yaml."""
    rig = {}
    if os.path.exists(cfg.rig_path):
        with open(cfg.rig_path) as f:
            rig = yaml.safe_load(f) or {}
    for k, v in values.items():
        rig[k] = np.asarray(v, dtype=float).tolist() if isinstance(v, (np.ndarray, np.generic, tuple, list)) \
            else v
    with open(cfg.rig_path, "w") as f:
        yaml.safe_dump(rig, f, sort_keys=False)

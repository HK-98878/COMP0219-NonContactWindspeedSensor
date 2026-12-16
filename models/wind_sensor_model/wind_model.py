"""Steady-state theoretical calibration for a camera-tracked spherical pendulum.

Python 3.10+; core model uses only the standard library. All speeds are m/s.
See README.md for geometry, assumptions and sources.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import math


@dataclass(frozen=True)
class Config:
    ball_mass_g: float = 3.2
    ball_diameter_mm: float = 40.0
    string_length_mm: float = 222.0
    string_length_definition: str = 'effective_pivot_to_ball_top'
    anchor_spacing_mm: float | None = None
    air_density_kg_m3: float = 1.225
    air_dynamic_viscosity_pa_s: float = 1.81e-5
    gravity_m_s2: float = 9.80665
    include_buoyancy: bool = True
    drag_model: str = 'reynolds'
    constant_drag_coefficient: float = 0.47
    drag_coefficient_scale: float = 1.0
    zero_angle_deg: float = 0.0
    max_calibration_angle_deg: float = 80.0
    calibration_step_deg: float = 0.5
    sensitivity_mass_range_g: tuple = (2.8, 3.6)
    sensitivity_drag_scale_range: tuple = (0.8, 1.2)

    def __post_init__(self):
        for name in ('ball_mass_g', 'ball_diameter_mm', 'string_length_mm',
                     'air_density_kg_m3', 'air_dynamic_viscosity_pa_s', 'gravity_m_s2',
                     'constant_drag_coefficient', 'drag_coefficient_scale', 'calibration_step_deg'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.drag_model not in ('reynolds', 'constant'):
            raise ValueError('drag_model must be reynolds or constant')
        if not math.isfinite(self.zero_angle_deg):
            raise ValueError('zero_angle_deg must be finite')
        if not 0 < self.max_calibration_angle_deg < 90:
            raise ValueError('max_calibration_angle_deg must be between 0 and 90')
        if self.anchor_spacing_mm is not None and (not math.isfinite(self.anchor_spacing_mm) or self.anchor_spacing_mm < 0):
            raise ValueError('anchor spacing must be finite and nonnegative')
        if self.string_length_definition == 'individual_string':
            if self.anchor_spacing_mm is None or self.anchor_spacing_mm >= 2*self.string_length_mm:
                raise ValueError('individual_string requires anchor spacing < twice string length')
        elif self.string_length_definition != 'effective_pivot_to_ball_top':
            raise ValueError('unknown string_length_definition')
        if self.effective_weight_n <= 0:
            raise ValueError('effective weight must be positive')
        for name in ('sensitivity_mass_range_g', 'sensitivity_drag_scale_range'):
            bounds = getattr(self, name)
            if len(bounds) != 2 or not all(math.isfinite(x) and x > 0 for x in bounds) or bounds[0] > bounds[1]:
                raise ValueError(f'{name} must contain two ordered positive values')

    @property
    def diameter_m(self):
        return self.ball_diameter_mm / 1000

    @property
    def area_m2(self):
        return math.pi * self.diameter_m**2 / 4

    @property
    def effective_weight_n(self):
        displaced_mass = self.air_density_kg_m3 * math.pi * self.diameter_m**3 / 6 if self.include_buoyancy else 0
        return (self.ball_mass_g/1000 - displaced_mass)*self.gravity_m_s2

    @property
    def effective_top_length_m(self):
        length = self.string_length_mm / 1000
        if self.string_length_definition == 'individual_string':
            return math.sqrt(length**2 - (self.anchor_spacing_mm/2000)**2)
        return length

    @property
    def centre_length_m(self):
        # Assumes the attachment, centre and resultant tension are collinear.
        return self.effective_top_length_m + self.diameter_m/2


def load_config(path=None):
    """Load settings; default is config.json beside this module."""
    path = Path(path) if path is not None else Path(__file__).with_name('config.json')
    return Config(**json.loads(path.read_text(encoding='utf-8')))


def reynolds_number(speed_m_s, cfg):
    return cfg.air_density_kg_m3 * abs(speed_m_s) * cfg.diameter_m / cfg.air_dynamic_viscosity_pa_s


def drag_coefficient(speed_m_s, cfg):
    """Clift–Gauvin smooth-sphere correlation, subcritical Re < 300,000."""
    if cfg.drag_model == 'constant':
        return cfg.constant_drag_coefficient * cfg.drag_coefficient_scale
    re = reynolds_number(speed_m_s, cfg)
    if re == 0:
        return math.inf  # limiting Cd; actual drag is zero
    if re >= 300_000:
        raise ValueError('Reynolds number outside the correlation range')
    return cfg.drag_coefficient_scale * (24/re*(1 + 0.15*re**0.687) + 0.42/(1 + 42500/re**1.16))


def drag_force_n(speed_m_s, cfg):
    speed = abs(float(speed_m_s))
    if not math.isfinite(speed):
        raise ValueError('speed must be finite')
    if speed == 0:
        return 0.0
    return 0.5*cfg.air_density_kg_m3*cfg.area_m2*drag_coefficient(speed, cfg)*speed**2


def angle_to_speed(angle_deg, cfg=None):
    """Convert a signed camera angle (degrees from vertical) to speed magnitude.

    Subtracts the configured zero-flow offset. Rejects angles outside the
    configured calibration range. Use cfg=load_config() once for video loops.
    """
    cfg = cfg if cfg is not None else load_config()
    theta = abs(float(angle_deg) - cfg.zero_angle_deg)
    if not math.isfinite(theta) or theta > cfg.max_calibration_angle_deg:
        raise ValueError('deflection outside configured calibration range')
    if theta == 0:
        return 0.0
    required_drag = cfg.effective_weight_n*math.tan(math.radians(theta))
    if cfg.drag_model == 'constant':
        return math.sqrt(2*required_drag/(cfg.air_density_kg_m3*cfg.area_m2*drag_coefficient(0, cfg)))
    # Drag is monotonic in the subcritical correlation; solve by bisection.
    lo = 0.0
    hi = 299999*cfg.air_dynamic_viscosity_pa_s/(cfg.air_density_kg_m3*cfg.diameter_m)
    if drag_force_n(hi, cfg) < required_drag:
        raise ValueError('required speed lies outside the correlation range')
    for _ in range(75):
        mid = (lo + hi)/2
        if drag_force_n(mid, cfg) < required_drag:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def speed_to_angle(speed_m_s, cfg=None):
    """Predict signed camera angle for signed flow; positive follows image x."""
    cfg = cfg if cfg is not None else load_config()
    speed = float(speed_m_s)
    angle = math.degrees(math.atan2(drag_force_n(speed, cfg), cfg.effective_weight_n))
    if angle > cfg.max_calibration_angle_deg:
        raise ValueError('predicted angle outside configured calibration range')
    return cfg.zero_angle_deg + math.copysign(angle, speed)


def pixel_angle_deg(pivot_xy, centre_xy):
    """Signed angle from downward vertical in a rectified side-view image.

    x increases right, y increases down. Pivot is the projected midpoint of
    the two supports, not one individual string attachment. Camera roll and
    perspective must already be corrected (or small roll handled by offset).
    """
    dx = centre_xy[0] - pivot_xy[0]
    dy = centre_xy[1] - pivot_xy[1]
    if not all(map(math.isfinite, (dx, dy))) or dy <= 0:
        raise ValueError('ball centre must be below pivot in the image')
    return math.degrees(math.atan2(dx, dy))


def pixels_to_speed(pivot_xy, centre_xy, cfg=None):
    return angle_to_speed(pixel_angle_deg(pivot_xy, centre_xy), cfg)


def centre_displacement_mm(angle_deg, cfg=None):
    """Ideal horizontal displacement and vertical rise relative to rest (mm)."""
    cfg = cfg if cfg is not None else load_config()
    theta = math.radians(float(angle_deg) - cfg.zero_angle_deg)
    if not math.isfinite(theta) or abs(math.degrees(theta)) > cfg.max_calibration_angle_deg + 1e-10:
        raise ValueError('deflection outside configured calibration range')
    radius_mm = 1000*cfg.centre_length_m
    return radius_mm*math.sin(theta), radius_mm*(1-math.cos(theta))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=float, help='camera angle in degrees from vertical')
    parser.add_argument('--config', type=Path, default=None)
    args = parser.parse_args()
    print(f'{angle_to_speed(args.angle, load_config(args.config)):.4f} m/s (theoretical estimate)')

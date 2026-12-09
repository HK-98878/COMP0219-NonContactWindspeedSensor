# Camera-Based Pendulum Anemometer: Pose-Corrected Angle Measurement

Implementation reference. Read fully before writing code.

## 1. Goal

Measure the swing angle θ of a wind-tunnel drag pendulum from video, **independent of camera position and orientation**. The camera may be moved (translated and rotated) between sessions, or possibly during a run. Correct for perspective using ArUco markers fixed to the pendulum mount, then convert θ to wind speed.

## 2. Physical setup (facts the code relies on)

- The pendulum bob hangs from **two strings in a V (bifilar) configuration**. The two upper anchor points define the swing axis, so the bob moves on a **circular arc in a single plane** (the *swing plane*), parallel to the airflow.
- The **effective pivot** is where the anchor axis crosses the swing plane (the midpoint of the anchors if the V is symmetric). It is **fixed relative to the mount**, so it is never tracked. It is a constant in the board frame (§4).
- **2 (optionally 3) small ArUco markers** are fixed to the mount on one rigid plate, **parallel to the swing plane and offset from it by ~5 mm** (exact value measured, signed, see §4).
- Markers are spread as far apart as possible, ideally on a diagonal across the region around the arc.
- The bob carries a trackable feature (small ArUco marker or high-contrast dot) whose plane offset from the swing plane is known.

> Assumption: the marker plate is parallel to the swing plane. Small non-parallelism causes small errors. The validation tests (§10) bound them.

## 3. Software stack

- Python ≥ 3.10, **OpenCV ≥ 4.7** (`opencv-contrib-python`), using the newer object API: `cv2.aruco.ArucoDetector`, `cv2.aruco.Board`, `cv2.aruco.CharucoBoard`, `cv2.aruco.CharucoDetector`, `board.matchImagePoints`. Do **not** use the removed pre-4.7 free functions (`cv2.aruco.detectMarkers`, `estimatePoseSingleMarkers`, etc.).
- numpy, scipy (circle fit refinement, rotation averaging), PyYAML, pytest.
- **Units: millimetres and radians everywhere internally.** Convert to degrees only for display.

## 4. Coordinate frames and conventions

**Camera frame (C):** OpenCV standard. +X right, +Y down, +Z forward (out of the lens).

**Board frame (B):** defined by the marker plate, with an origin chosen by the user (for example the top-left corner of marker 0).
- +X: along the plate, roughly downwind
- +Y: along the plate, roughly downward (gravity-ish; exact vertical comes from the zero calibration in §8.3)
- +Z: **into the plate, away from the camera** (right-handed: X × Y = Z)
- Board plane is Z = 0.

**Swing plane:** Z = `z_swing` in B (signed mm). If the swing plane is between the plate and the camera, `z_swing` is **negative**. Getting this sign wrong produces a parallax error that grows with camera obliquity, which the multi-position test (§10.3) will expose.

**Bob feature plane:** Z = `z_bob` in B (signed mm). Usually `z_swing` ± half the bob thickness.

**Pose:** `solvePnP` returns `rvec, tvec` mapping B → C: `X_c = R @ X_b + t`.

**Marker corner order:** ArUco returns corners as TL, TR, BR, BL in the marker's own orientation. With the board frame above and a marker of side `s` whose TL corner is at `(x, y)`:

```
TL = (x,     y,     0)
TR = (x + s, y,     0)
BR = (x + s, y + s, 0)
BL = (x,     y + s, 0)
```

Always build the board with **explicit object points** via `cv2.aruco.Board(objPoints, dictionary, ids)`. Do not use GridBoard. Verify by drawing axes with `cv2.drawFrameAxes` on a real frame: X should point downwind and Y down.

## 5. Configuration (`config.yaml`)

Everything measured lives here. Nothing physical is hard-coded.

```yaml
camera:
  calibration_file: calib/camera.npz      # K, dist, image size, RMS error

aruco:
  dictionary: DICT_4X4_50
  detect_inverted: false                  # true if white-on-black markers on a dark mount
  corner_refinement: subpix

board:                                    # all in mm, board frame
  markers:
    - id: 0
      side: 20.0
      top_left: [0.0, 0.0]
    - id: 1
      side: 20.0
      top_left: [140.0, 90.0]             # TODO: measure from the actual plate drawing

geometry:
  z_swing: -5.0                           # TODO: measure; signed, see §4
  z_bob: -5.0                             # TODO: measure
  pivot_xy: null                          # filled by pivot calibration (§8.2)
  rest_direction: null                    # unit vector, filled by zero calibration (§8.3)

pose:
  mode: static                            # static | dynamic
  static_frames: 120                      # frames used to estimate the frozen pose
  max_reproj_error_px: 0.6                # reject frames above this

bob:
  method: aruco                           # aruco | blob
  aruco_id: 10
  # blob params if used: hsv range, min area, etc.

windspeed:
  model: empirical                        # empirical | physical
  coeffs: null                            # filled by calibration against reference (§9)
```

## 6. Module layout

```
pendulum_vision/
  config.py          # load and validate config, dataclasses
  calibrate_camera.py# ChArUco intrinsics calibration CLI
  board.py           # build cv2.aruco.Board from config; detector factory
  pose.py            # per-frame pose, static multi-frame pose, dynamic smoothing
  geometry.py        # undistort, back-project, ray-plane intersection (pure numpy)
  bob.py             # bob detection → pixel coordinates (subpixel)
  angle.py           # in-plane coords → θ, using pivot and rest direction
  circlefit.py       # Kasa + geometric least-squares circle fit
  calibrate_rig.py   # pivot calibration (§8.2), zero calibration (§8.3)
  windspeed.py       # θ → v models and fitting
  run.py             # main pipeline: video/camera → CSV of t, θ, v, quality flags
  overlay.py         # debug rendering (axes, rectified bob path, fitted circle)
tests/
  test_geometry.py   # synthetic camera round-trip tests (§10.1)
  test_pose.py
  test_circlefit.py
  test_angle.py
```

`geometry.py` and `circlefit.py` must be pure numpy with no OpenCV image dependency, so they can be unit tested synthetically.

## 7. Pipeline

### 7.1 Camera intrinsics (once per camera and lens/focus setting)

- Use a ChArUco board (`cv2.aruco.CharucoBoard`, `cv2.aruco.CharucoDetector.detectBoard`), with 20–40 views covering the whole frame, including corners and tilted views.
- Get object/image points via `board.matchImagePoints(charucoCorners, charucoIds)` → `cv2.calibrateCamera`.
- Save K, dist, image size and RMS. **Target RMS < 0.5 px.** Warn above that.
- If focus or zoom changes, recalibrate. Intrinsics are not corrected by the markers.

### 7.2 Marker detection

- `ArucoDetector(dictionary, params)` with `params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX` and `params.detectInvertedMarker` from config.
- Keep only IDs in the board config. Bob marker IDs are handled separately in `bob.py`.
- Detect on the **raw (distorted)** image. Pass `K, dist` to `solvePnP` rather than undistorting the image first.

### 7.3 Pose estimation

**Per-frame:** `objPts, imgPts = board.matchImagePoints(corners, ids)`. Require all board markers, or at least 2 if 3 exist. Then:
1. `cv2.solvePnP(objPts, imgPts, K, dist, flags=cv2.SOLVEPNP_IPPE)` (planar, robust initial solve)
2. `cv2.solvePnPRefineLM(...)`
3. Compute the RMS reprojection error and reject the frame if it exceeds `max_reproj_error_px`.

**Static mode (default, camera fixed during a run):**
- Collect `static_frames` valid frames at session start.
- **Stack** all frames' object and image points into one array (the same object points repeated) and solve a single PnP (IPPE init, then LM refine) over the stack. This is the frozen session pose.
- Report the per-frame pose spread (std of rotation angle in degrees, translation in mm) as a quality metric.
- Optionally re-check every N seconds: if the current pose deviates from the frozen pose beyond a threshold, flag "camera moved" and re-estimate.

**Dynamic mode (camera may move during a run):**
- Per-frame pose, smoothed: average rotations on SO(3) (`scipy.spatial.transform.Rotation.mean` over a sliding window, or an exponential filter on quaternions with sign alignment) and translation with the same window.
- Expect more jitter in θ. Document this in the output quality flags.

**Pose ambiguity guard:** with near-frontal views, IPPE returns two solutions. Using all corners of ≥ 2 well-separated markers in one solve normally resolves this. Also log the reprojection error of the second IPPE solution (`solvePnPGeneric`). If the two errors are within ~10%, flag the frame as ambiguous.

### 7.4 Back-projection and ray-plane intersection (`geometry.py`)

For pixel `p` and plane `Z_b = z0`:

```python
# 1. Undistort to normalized camera coordinates
xn = cv2.undistortPoints(p.reshape(-1,1,2), K, dist).reshape(-1,2)   # (x, y)
d_c = np.column_stack([xn, np.ones(len(xn))])                          # ray directions in C

# 2. Express camera centre and rays in board frame
R = cv2.Rodrigues(rvec)[0]
C_b = -R.T @ tvec.ravel()          # camera centre in B
d_b = d_c @ R                      # == (R.T @ d_c.T).T

# 3. Intersect with plane Z = z0
s = (z0 - C_b[2]) / d_b[:, 2]
P_b = C_b + s[:, None] * d_b       # (N, 3); P_b[:, :2] are in-plane coords (mm)
```

Guard against `|d_b[:,2]|` near 0 (camera viewing edge-on) and against `s <= 0` (point behind the camera). Raise or flag.

### 7.5 Bob tracking (`bob.py`)

- **ArUco method:** detect `bob.aruco_id` and use the mean of its 4 refined corners as the bob pixel. (The centre of a projected square is not exactly the corner mean under perspective. Better: intersect the diagonals TL–BR and TR–BL in pixel space.)
- **Blob method:** threshold, take the largest valid contour, use the intensity-weighted centroid.
- Intersect the bob pixel with plane `z_bob` (§7.4).
- **Do not** use the bob marker's in-plane rotation as θ unless the bob is confirmed rotationally locked to the strings. If both strings meet at one attachment point, the bob can pivot there.
- Recommend short exposure to avoid motion blur. Note that rolling shutter can skew a fast-moving bob.

### 7.6 Angle (`angle.py`)

With the bob at `b = P_b[:2]`, the pivot at `c = pivot_xy` and the unit rest direction `r` (pivot → bob at zero wind):

```python
v = b - c
theta = np.arctan2(r[0]*v[1] - r[1]*v[0], r[0]*v[0] + r[1]*v[1])   # signed angle from r to v
```

Choose the sign convention so that downwind deflection is positive, and document it. Also output `|v|` (effective length) per frame: it should be constant, and deviations are a quality signal.

## 8. Rig calibration (once per rig build, or after any mount change)

### 8.1 Measure board geometry

Marker positions and sizes go in `config.yaml`. Use the CAD or print file rather than ruler measurements where possible. Errors here scale directly into pose error.

### 8.2 Pivot calibration

1. With no wind, swing the pendulum by hand over the **largest safe amplitude** (≥ ±15°, more is better).
2. Use a static pose. Collect bob in-plane positions over several swings.
3. Fit a circle: algebraic (Kasa) for the initial guess, then geometric least squares (`scipy.optimize.least_squares` on radial residuals).
4. Save `pivot_xy` (centre) and the effective length (radius). Report the RMS radial residual.
5. Sanity check: compare `pivot_xy` against the physically expected anchor midpoint. Warn if it differs by more than a few mm.

### 8.3 Zero (vertical) calibration

1. With no wind and the bob at rest, average bob position over ~2 s.
2. `rest_direction = normalize(b_rest - pivot_xy)`.
3. This defines θ = 0 and absorbs any tilt between the plate's Y axis and gravity, or a non-level tunnel. It is **required**: do not assume the board Y axis is vertical.

## 9. Wind speed

**Physical model (for intuition and sanity checks):**
For drag on the bob only, `tan θ = F_D / (m g)` with `F_D = ½ ρ C_d A v²`, which gives `v = sqrt(2 m g tan θ / (ρ C_d A))`. This ignores string drag, buoyancy and the variation of C_d with Reynolds number.

**Empirical model (default):** calibrate against a reference (pitot tube or reference anemometer) at several tunnel speeds and fit `v = k · sqrt(tan θ)`. Allow an optional polynomial in `sqrt(tan θ)` if residuals show curvature. Store the coefficients and the fit RMS. Correct for air density (ρ from temperature and pressure) if the conditions vary.

**Dynamics:** the bob oscillates, so report θ and v as a filtered value (configurable low-pass or window mean) plus the raw per-frame series.

## 10. Testing and validation

### 10.1 Synthetic unit tests (must pass before touching real data)

- **Round trip:** choose K, dist, a random board pose (tilt up to 45° on two axes, varied distance), and a set of 3D points on plane Z = z0. Project them with `cv2.projectPoints`, then back-project with `geometry.py`. The recovered points must match to < 1e-6 mm (no noise).
- **Pose recovery:** project the board corners, add Gaussian pixel noise (σ = 0.2 px), and run `pose.py`. Check that the static-mode stacked solve beats the per-frame solve.
- **End-to-end θ:** synthesise a bob on a circle about a known pivot at known θ values and project it from several poses. The recovered θ must match within a tolerance consistent with the noise.
- **Offset sign:** confirm that using the wrong sign of `z_swing` produces an error that grows with obliquity, so the test is sensitive to the sign.
- **Circle fit:** a noisy arc of ±15° recovers centre and radius within expected tolerances.

### 10.2 Real-data quality metrics (logged per session)

Logged per session: intrinsics RMS, pose reprojection error, pose spread (static) or jitter (dynamic), ambiguity flags, the effective-length std, and the circle-fit residual.

### 10.3 Multi-position validation (the key acceptance test)

Fix the bob at several known angles (a jig, or repeatable tunnel speeds) and record from **≥ 5 camera positions**: varied distance, ±30° yaw, ±20° pitch, some roll. Corrected θ must agree across positions within the error budget.
- If the error correlates with obliquity → suspect the `z_swing`/`z_bob` sign or value, or board geometry.
- If there is a constant offset across positions → suspect the zero calibration.
- If the error grows with θ → suspect the pivot calibration.

## 11. Error budget guidance

- With v ∝ sqrt(tan θ), a fractional error ε in tan θ gives ≈ ε/2 in v.
- An uncorrected camera yaw φ scales tan θ by cos φ: 10° gives ≈ 0.8 % low speed, and 20° gives ≈ 3 % low. The correction should reduce this to below the pose-noise floor.
- Pose rotation accuracy improves roughly with marker **separation** (baseline), more than with marker size. Keep each marker at least 40–60 px across in the image at the furthest camera position.

## 12. Marker manufacturing notes

- Each marker needs a light surround of about one cell width (a quiet zone) on all sides. A light, matte mounting plate can serve as the quiet zone.
- On a dark mount, use **inverted (white-on-black)** markers with `detectInvertedMarker = True` so that the mount acts as the border.
- Use DICT_4X4_50 (biggest cells per marker size). Markers must not touch each other or other dark features.
- Print all board markers on **one rigid plate** (laser engraved or matte vinyl on aluminium). Avoid gloss, because glare washes out edges at oblique camera angles.

## 13. Outputs

`run.py` writes a CSV with columns: `t, theta_rad, theta_deg, v_ms, v_filtered_ms, bob_x_mm, bob_y_mm, eff_length_mm, reproj_err_px, flags`. It can optionally write an overlay video (`overlay.py`) showing the board axes, the rectified bob trail, the fitted circle, and θ as text.

## 14. Open items for the user to fill in

- [ ] Marker IDs, sizes and exact positions on the plate (`board.markers`)
- [ ] Signed `z_swing` and `z_bob` (mm)
- [ ] Bob tracking method and feature
- [ ] Static or dynamic pose mode (does the camera move *during* a run?)
- [ ] Reference instrument and tunnel speed points for the wind-speed fit
- [ ] Frame rate, exposure, resolution

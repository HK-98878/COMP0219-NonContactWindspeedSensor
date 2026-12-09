"""Ball detection: colour mask -> contours -> RANSAC circle fit, with ROI tracking.

Pipeline per frame:
  1. Predict where the ball is from the last two detections (constant velocity).
  2. Only threshold / find contours inside a box around that prediction (ROI).
     If there is no prediction, or the ROI search fails, search the full frame.
  3. For the few largest contours, fit a circle with RANSAC over the contour
     points (radius-constrained), then refine with an algebraic (Taubin) fit on
     the inliers. Points from blobs merged onto the ball are rejected as outliers.
  4. Accept the best circle whose inliers cover enough of its circumference.

All coordinates are in the raw (distorted) image; undistort the centre afterwards.
"""

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

# Number of points an 8-connected digital circle of radius r has, per unit r
# (used to turn an inlier count into a "fraction of circumference" score).
_POINTS_PER_RADIUS = 4.0 * math.sqrt(2.0)

# Handy HSV presets (OpenCV hue is 0..179). Each is a list of (lo, hi) ranges so
# red can wrap around 0.
HSV_PRESETS = {
    "orange": [((0, 120, 120), (80, 255, 255))],  # range used in run.py
    "red": [((0, 100, 100), (10, 255, 255)), ((170, 100, 100), (179, 255, 255))],
}


@dataclass
class Circle:
    cx: float
    cy: float
    r: float
    inliers: int        # contour points within the inlier band
    coverage: float     # inliers / expected points on the full circumference (0..1)
    mode: str           # "roi" or "full"

    @property
    def score(self):
        """Ranking used to pick between candidates: inliers weighted by coverage."""
        return self.inliers * self.coverage


def fit_circle_taubin(pts):
    """Algebraic circle fit (Taubin). pts: (N, 2) float array. Returns (cx, cy, r) or None.

    Closed form: smallest eigenvector of a 3x3 matrix. Less biased than the
    Kasa fit when only an arc is visible.
    """
    mean = pts.mean(axis=0)
    u = pts[:, 0] - mean[0]
    v = pts[:, 1] - mean[1]
    z = u * u + v * v
    zm = z.mean()
    if zm <= 0:
        return None
    s = 2.0 * math.sqrt(zm)
    A = np.column_stack(((z - zm) / s, u, v))
    _, vecs = np.linalg.eigh(A.T @ A)
    a = vecs[:, 0]  # eigenvector of smallest eigenvalue
    a0 = a[0] / s
    if abs(a0) < 1e-12:
        return None  # points are (nearly) collinear
    a3 = -zm * a0
    cx = -a[1] / (2.0 * a0) + mean[0]
    cy = -a[2] / (2.0 * a0) + mean[1]
    disc = a[1] * a[1] + a[2] * a[2] - 4.0 * a0 * a3
    if disc <= 0:
        return None
    return cx, cy, math.sqrt(disc) / (2.0 * abs(a0))


class BallTracker:
    """Tracks one coloured ball. Call update(frame) once per frame.

    Parameters
    ----------
    hsv_ranges : list of ((h,s,v), (h,s,v)) or a key of HSV_PRESETS
    r_min, r_max : global radius limits in pixels (r_max=None: half the smaller
        frame dimension). Set these from the real ball size where possible.
    track : if False, always search the full frame (no ROI)
    roi_scale : ROI half-width = roi_scale * r + predicted motion
    radius_tol : while tracking, radius may change by at most this fraction per frame
    ransac_iters : RANSAC hypotheses per contour while tracking (ROI search)
    acquire_iters : RANSAC hypotheses per contour for full-frame searches (rare,
        and without a radius prior, so more are affordable and needed)
    inlier_thresh, inlier_thresh_rel, inlier_thresh_max :
        inlier band = clip(rel * r, abs px, max px). The relative part allows for
        slight ellipticity (distortion) on big balls; the cap stops huge circles
        from swallowing whole contours.
    min_coverage : while tracking, reject circles whose inliers cover less of the
        circumference than this
    acquire_min_coverage : same, for full-frame searches. Stricter, so that with the
        ball out of view the tracker doesn't lock onto some roughly round blob
    max_candidates : how many of the largest contours to try
    min_area : ignore contours smaller than this (px^2)
    max_points : subsample contour to at most this many points for RANSAC scoring
    open_ksize : morphological opening kernel size to break thin bridges (0 = off)
    """

    def __init__(self, hsv_ranges="orange", *, r_min=4.0, r_max=None, track=True,
                 roi_scale=2.0, radius_tol=0.25, ransac_iters=64, acquire_iters=256,
                 inlier_thresh=1.5, inlier_thresh_rel=0.02, inlier_thresh_max=4.0,
                 min_coverage=0.35, acquire_min_coverage=0.6,
                 max_candidates=3, min_area=30.0, max_points=400, open_ksize=0,
                 seed=0):
        if isinstance(hsv_ranges, str):
            hsv_ranges = HSV_PRESETS[hsv_ranges]
        self.hsv_ranges = [(np.array(lo, np.uint8), np.array(hi, np.uint8))
                           for lo, hi in hsv_ranges]
        self.r_min = r_min
        self.r_max = math.inf if r_max is None else r_max
        self.track = track
        self.roi_scale = roi_scale
        self.radius_tol = radius_tol
        self.ransac_iters = ransac_iters
        self.acquire_iters = acquire_iters
        self.inlier_thresh = inlier_thresh
        self.inlier_thresh_rel = inlier_thresh_rel
        self.inlier_thresh_max = inlier_thresh_max
        self.min_coverage = min_coverage
        self.acquire_min_coverage = acquire_min_coverage
        self.max_candidates = max_candidates
        self.min_area = min_area
        self.max_points = max_points
        self._kernel = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
                        if open_ksize and open_ksize > 1 else None)
        self._rng = np.random.default_rng(seed)

        self.last_roi = None       # (x0, y0, x1, y1) of the last search window
        self.last_timings = {}     # seconds per stage for the last update()
        self.reset()

    def reset(self):
        """Forget the track; the next update() searches the full frame."""
        self._hist = []  # last <=2 Circles

    # ------------------------------------------------------------------ public

    def update(self, frame):
        """Detect the ball in a BGR frame. Returns a Circle or None."""
        t_start = time.perf_counter()
        self.last_timings = {"mask": 0.0, "contours": 0.0, "fit": 0.0}
        h, w = frame.shape[:2]
        r_max = min(self.r_max, 0.5 * min(h, w))

        result = None
        pred = self._predict() if self.track else None
        if pred is not None:
            cx, cy, r, speed = pred
            half = self.roi_scale * r + speed
            roi = (max(0, int(cx - half)), max(0, int(cy - half)),
                   min(w, int(math.ceil(cx + half)) + 1), min(h, int(math.ceil(cy + half)) + 1))
            rlo = max(self.r_min, r * (1.0 - self.radius_tol))
            rhi = min(r_max, r * (1.0 + self.radius_tol))
            if roi[2] - roi[0] > 2 and roi[3] - roi[1] > 2:
                result = self._detect(frame, roi, rlo, rhi, (cx, cy, r), "roi")

        if result is None:
            # Acquisition / reacquisition: full frame, global radius limits.
            result = self._detect(frame, (0, 0, w, h), self.r_min, r_max, None, "full")

        if result is None:
            self.reset()
        else:
            self._hist = (self._hist + [result])[-2:]
        self.last_timings["total"] = time.perf_counter() - t_start
        return result

    # ----------------------------------------------------------------- helpers

    def _predict(self):
        if not self._hist:
            return None
        c = self._hist[-1]
        if len(self._hist) == 1:
            return c.cx, c.cy, c.r, 0.0
        p = self._hist[-2]
        vx, vy = c.cx - p.cx, c.cy - p.cy
        return c.cx + vx, c.cy + vy, c.r, math.hypot(vx, vy)

    def _mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo, hi = self.hsv_ranges[0]
        mask = cv2.inRange(hsv, lo, hi)
        for lo, hi in self.hsv_ranges[1:]:
            mask |= cv2.inRange(hsv, lo, hi)
        if self._kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return mask

    def _detect(self, frame, roi, rlo, rhi, seed_circle, mode):
        self.last_roi = roi
        x0, y0, x1, y1 = roi
        tm = self.last_timings

        t = time.perf_counter()
        mask = self._mask(frame[y0:y1, x0:x1])
        t2 = time.perf_counter(); tm["mask"] += t2 - t

        # CHAIN_APPROX_NONE: evenly spaced boundary points, which a least-squares
        # fit needs (SIMPLE keeps only the ends of straight runs).
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
                                       offset=(x0, y0))
        cands = [c for c in contours if len(c) >= 8]
        if len(cands) > self.max_candidates:
            cands.sort(key=cv2.contourArea, reverse=True)
            cands = cands[:self.max_candidates]
        cands = [c for c in cands if cv2.contourArea(c) >= self.min_area]
        t3 = time.perf_counter(); tm["contours"] += t3 - t2

        min_cov = self.min_coverage if mode == "roi" else self.acquire_min_coverage
        best = None
        for c in cands:
            circ = self._fit(c.reshape(-1, 2).astype(np.float64), rlo, rhi, seed_circle, mode)
            if circ is not None and circ.coverage >= min_cov and \
                    (best is None or circ.score > best.score):
                best = circ
        tm["fit"] += time.perf_counter() - t3
        return best

    def _band(self, r):
        return np.clip(self.inlier_thresh_rel * r, self.inlier_thresh, self.inlier_thresh_max)

    def _fit(self, pts, rlo, rhi, seed_circle, mode):
        """RANSAC circle on contour points, refined with Taubin on inliers."""
        mean = pts.mean(axis=0)
        P = pts - mean  # centred for numerical conditioning
        n = len(P)
        S = P[::int(math.ceil(n / self.max_points))] if n > self.max_points else P

        # --- hypotheses: circumcircles of point triplets (vectorised).
        # Contour points are ordered, so take triplets (i, i+g, i+2g) with log-uniform
        # spacing g: small g keeps all three on one structure even when the ball is a
        # small part of a long merged contour; large g gives well-spread triplets.
        m = len(S)
        gmax = max(2, m // 3)
        gmin = min(gmax, max(2, m // 50))
        iters = self.ransac_iters if mode == "roi" else self.acquire_iters
        i0 = self._rng.integers(0, m, iters)
        g = np.exp(self._rng.uniform(math.log(gmin), math.log(gmax) + 1e-9, iters)).astype(np.intp)
        idx = np.stack((i0, (i0 + g) % m, (i0 + 2 * g) % m), axis=1)
        a, b, c = S[idx[:, 0]], S[idx[:, 1]], S[idx[:, 2]]
        ax, ay, bx, by, cx, cy = a[:, 0], a[:, 1], b[:, 0], b[:, 1], c[:, 0], c[:, 1]
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
            uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
        rr = np.hypot(ax - ux, ay - uy)
        if seed_circle is not None:  # also test last frame's (predicted) circle
            ux = np.append(ux, seed_circle[0] - mean[0])
            uy = np.append(uy, seed_circle[1] - mean[1])
            rr = np.append(rr, seed_circle[2])
        valid = np.isfinite(rr) & (rr >= rlo) & (rr <= rhi)
        if not valid.any():
            return None
        ux, uy, rr = ux[valid], uy[valid], rr[valid]

        # --- score: inliers * coverage (~ inliers^2 / r). Raw inlier count would let a
        # huge circle along a straight edge (e.g. a merged strip) beat the ball's arc.
        # |d - r| < band  <=>  (r - band)^2 < d^2 < (r + band)^2   (no sqrt)
        dx = S[:, 0] - ux[:, None]
        dy = S[:, 1] - uy[:, None]
        d2 = dx * dx + dy * dy
        band = self._band(rr)
        lo = np.maximum(rr - band, 0.0)
        hi = rr + band
        counts = ((d2 > (lo * lo)[:, None]) & (d2 < (hi * hi)[:, None])).sum(axis=1)
        k = int(np.argmax(counts * counts / rr))
        if counts[k] < 5:
            return None
        fx, fy, fr = ux[k], uy[k], rr[k]

        # --- refine: inliers on the full point set -> Taubin, twice
        for _ in range(2):
            inl = np.abs(np.hypot(P[:, 0] - fx, P[:, 1] - fy) - fr) < self._band(fr)
            if inl.sum() < 5:
                return None
            fit = fit_circle_taubin(P[inl])
            if fit is None:
                return None
            fx, fy, fr = fit
        if not (rlo <= fr <= rhi):
            return None
        n_inl = int((np.abs(np.hypot(P[:, 0] - fx, P[:, 1] - fy) - fr) < self._band(fr)).sum())
        coverage = min(1.0, n_inl / (_POINTS_PER_RADIUS * fr))
        return Circle(fx + mean[0], fy + mean[1], fr, n_inl, coverage, mode)

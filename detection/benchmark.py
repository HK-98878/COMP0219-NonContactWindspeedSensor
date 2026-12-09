"""Benchmark ball detection methods: timing per stage, and accuracy where ground truth exists.

Methods compared:
  legacy       full-frame mask, largest contour, minEnclosingCircle (the old run.py method)
  ransac_full  BallTracker with tracking off (full-frame search every frame)
  ransac_roi   BallTracker with ROI tracking

Sources (pick one; default is synthetic):
  synthetic    Rendered pendulum sequence at the camera resolution with known ball
               centre. Scenarios: clean, merge (ball swings across a same-colour
               strip, so the blobs merge), clutter (merge + a larger same-colour
               blob elsewhere + specks).
  --images     Real frames (glob), treated as a sequence. No ground truth: timing,
               detection rate and frame-to-frame jitter only.
  --camera N   Capture N live frames on the Pi (same config as run.py) and time them.

Examples:
  python benchmark.py
  python benchmark.py --scenarios merge --frames 1200 --save-dir out/
  python benchmark.py --images "frames/*.png"
  python benchmark.py --camera 600
"""

import argparse
import glob
import math
import os
import time

import cv2
import numpy as np

from ball_tracker import BallTracker, Circle, HSV_PRESETS

SIZE = (1332, 990)  # (w, h) of the 120 fps sensor mode used in run.py


# --------------------------------------------------------------------- methods

class LegacyDetector:
    """The original detection: largest contour + minimum enclosing circle."""

    def __init__(self, hsv_ranges):
        self.hsv_ranges = [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in hsv_ranges]
        self.last_timings = {}
        self.last_roi = None

    def reset(self):
        pass

    def update(self, frame):
        tm = self.last_timings = {}
        t0 = time.perf_counter()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lo, hi = self.hsv_ranges[0]
        mask = cv2.inRange(hsv, lo, hi)
        for lo, hi in self.hsv_ranges[1:]:
            mask |= cv2.inRange(hsv, lo, hi)
        t1 = time.perf_counter()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        t2 = time.perf_counter()
        out = None
        if contours:
            (x, y), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
            out = Circle(x, y, r, 0, 1.0, "full")
        t3 = time.perf_counter()
        tm.update(mask=t1 - t0, contours=t2 - t1, fit=t3 - t2, total=t3 - t0)
        return out


def make_methods(hsv_ranges, args):
    kw = dict(r_min=args.r_min, r_max=args.r_max, ransac_iters=args.iters,
              acquire_iters=args.acquire_iters,
              open_ksize=args.open_ksize)
    return {
        "legacy": LegacyDetector(hsv_ranges),
        "ransac_full": BallTracker(hsv_ranges, track=False, **kw),
        "ransac_roi": BallTracker(hsv_ranges, track=True, **kw),
    }


# ------------------------------------------------------------------- synthetic

def hsv_to_bgr(h, s, v):
    return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


class SyntheticScene:
    """Pendulum ball over a cluttered grey background, rendered with anti-aliasing."""

    def __init__(self, scenario, n_frames, size=SIZE, radius=40.0, fps=120.0, seed=1):
        self.n = n_frames
        self.w, self.h = size
        self.r = radius
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.pivot = (self.w / 2, 60.0)
        self.length = 0.62 * self.h
        self.ball_bgr = hsv_to_bgr(12, 220, 230)   # orange, inside the "orange" preset
        self.bg = self._background(scenario)

    def _background(self, scenario):
        w, h = self.w, self.h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grey = 70 + 50 * (xx / w) + 20 * np.sin(yy / 90.0)
        bg = np.repeat(grey[..., None], 3, axis=2)
        for y in range(150, h, 170):                      # grey structural bars
            cv2.rectangle(bg, (0, y), (w, y + 28), (115, 118, 120), -1)
        col = tuple(float(c) for c in self.ball_bgr)
        if scenario in ("merge", "clutter"):
            # Same-colour vertical strip the ball swings across (e.g. a cable/fixture)
            sx = int(self.pivot[0] + 0.45 * self.length * 0.34)
            cv2.rectangle(bg, (sx - 3, int(0.45 * h)), (sx + 3, h), col, -1)
        if scenario == "clutter":
            # Bigger same-colour blob elsewhere (e.g. the pivot mount) + specks
            cv2.ellipse(bg, (int(0.15 * w), int(0.2 * h)), (80, 55), 15, 0, 360, col, -1)
            for _ in range(25):
                p = (int(self.rng.uniform(0, w)), int(self.rng.uniform(0, h)))
                cv2.circle(bg, p, int(self.rng.integers(1, 4)), col, -1)
        bg += self.rng.normal(0, 4, bg.shape).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
        return bg

    def centre(self, i):
        t = i / self.fps
        theta = math.radians(22 * math.sin(2 * math.pi * 0.8 * t) + 4 * math.sin(2 * math.pi * 3.1 * t))
        return (self.pivot[0] + self.length * math.sin(theta),
                self.pivot[1] + self.length * math.cos(theta))

    def frame(self, i):
        cx, cy = self.centre(i)
        img = self.bg.copy()
        cv2.line(img, (int(self.pivot[0]), int(self.pivot[1])), (int(cx), int(cy)),
                 (225, 225, 225), 2, cv2.LINE_AA)
        # Ball: supersampled coverage (anti-aliased edge) with simple shading
        r, ss = self.r, 4
        x0, y0 = int(cx - r) - 2, int(cy - r) - 2
        x1, y1 = int(cx + r) + 3, int(cy + r) + 3
        # OpenCV convention: pixel i is centred at coordinate i
        ys = (np.arange(y0 * ss, y1 * ss) + 0.5) / ss - 0.5
        xs = (np.arange(x0 * ss, x1 * ss) + 0.5) / ss - 0.5
        inside = ((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2) <= r * r
        alpha = inside.reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3))[..., None]
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        shade = 1.0 - 0.25 * np.clip(np.hypot(xx - (cx - 0.3 * r), yy - (cy - 0.3 * r)) / r, 0, 1.5)
        ball = self.ball_bgr * shade[..., None]
        ball += self.rng.normal(0, 4, ball.shape).astype(np.float32)
        patch = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = alpha * ball + (1 - alpha) * patch
        return np.clip(img, 0, 255).astype(np.uint8), (cx, cy)


# ------------------------------------------------------------------- reporting

def stats_ms(xs):
    a = np.asarray(xs) * 1e3
    return a.mean(), np.percentile(a, 50), np.percentile(a, 95), a.max()


def report(name, rec, radius=None):
    print(f"\n  {name}")
    tot = rec["total"]
    mean, p50, p95, mx = stats_ms(tot)
    print(f"    total ms   mean {mean:6.3f}  p50 {p50:6.3f}  p95 {p95:6.3f}  max {mx:6.3f}"
          f"   (~{1000 / mean:5.0f} fps detection-only)")
    for stage in ("mask", "contours", "fit"):
        m, _, p, _ = stats_ms(rec[stage])
        print(f"    {stage:9s}  mean {m:6.3f}  p95 {p:6.3f}")
    n = len(tot)
    det = sum(c is not None for c in rec["circles"])
    line = f"    detected {det}/{n}"
    if rec["circles"] and rec["circles"][0] is not None and hasattr(rec["circles"][0], "mode"):
        full = sum(c is not None and c.mode == "full" for c in rec["circles"])
        line += f"   full-frame searches {full}"
    print(line)
    if rec["gt"]:
        errs = np.array([math.hypot(c.cx - g[0], c.cy - g[1]) if c is not None else np.inf
                         for c, g in zip(rec["circles"], rec["gt"])])
        ok = np.isfinite(errs)
        fail = np.sum(~ok | (errs > 0.5 * radius))
        e = errs[ok]
        if len(e):
            print(f"    centre err px   mean {e.mean():7.3f}  p50 {np.median(e):7.3f}  "
                  f"p95 {np.percentile(e, 95):7.3f}  max {e.max():7.3f}   failures(>r/2) {fail}")
        rerr = np.array([abs(c.r - radius) for c in rec["circles"] if c is not None])
        if len(rerr):
            print(f"    radius err px   mean {rerr.mean():7.3f}  max {rerr.max():7.3f}")
    else:
        pts = np.array([(c.cx, c.cy) for c in rec["circles"] if c is not None])
        if len(pts) > 2:
            jit = np.hypot(*np.diff(pts, axis=0).T)
            print(f"    frame-to-frame centre motion px   p50 {np.median(jit):.3f}  max {jit.max():.3f}")


def annotate(frame, circle, roi, gt=None):
    out = frame.copy()
    if roi is not None:
        cv2.rectangle(out, roi[:2], (roi[2] - 1, roi[3] - 1), (255, 255, 0), 1)
    if gt is not None:
        cv2.drawMarker(out, (int(round(gt[0])), int(round(gt[1]))), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
    if circle is not None:
        cv2.circle(out, (int(round(circle.cx)), int(round(circle.cy))), int(round(circle.r)), (255, 255, 255), 1)
        cv2.drawMarker(out, (int(round(circle.cx)), int(round(circle.cy))), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    return out


def run_sequence(frames, methods, warmup, save_dir=None, save_every=10):
    """frames: iterable of (image, gt_or_None). Each method sees every frame in order."""
    recs = {m: {"mask": [], "contours": [], "fit": [], "total": [], "circles": [], "gt": []} for m in methods}
    for det in methods.values():
        det.reset()
    for i, (img, gt) in enumerate(frames):
        for name, det in methods.items():
            c = det.update(img)
            if save_dir and i % save_every == 0:
                cv2.imwrite(os.path.join(save_dir, f"{name}_{i:05d}.png"), annotate(img, c, det.last_roi, gt))
            if i < warmup:
                continue
            r = recs[name]
            for k in ("mask", "contours", "fit", "total"):
                r[k].append(det.last_timings.get(k, 0.0))
            r["circles"].append(c)
            if gt is not None:
                r["gt"].append(gt)
    return recs


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--images", help="glob of real frames, processed in sorted order")
    src.add_argument("--camera", type=int, metavar="N", help="capture N live frames (Pi only)")
    ap.add_argument("--scenarios", default="clean,merge,clutter", help="synthetic scenarios, comma separated")
    ap.add_argument("--frames", type=int, default=600, help="synthetic frames per scenario (600 = 5 s at 120 fps)")
    ap.add_argument("--radius", type=float, default=40.0, help="synthetic ball radius px")
    ap.add_argument("--hsv", default="orange", choices=sorted(HSV_PRESETS))
    ap.add_argument("--methods", default="legacy,ransac_full,ransac_roi")
    ap.add_argument("--r-min", type=float, default=4.0)
    ap.add_argument("--r-max", type=float, default=None)
    ap.add_argument("--iters", type=int, default=64, help="RANSAC hypotheses per contour (ROI)")
    ap.add_argument("--acquire-iters", type=int, default=256, help="RANSAC hypotheses per contour (full frame)")
    ap.add_argument("--open-ksize", type=int, default=0, help="morphological opening kernel (0 = off)")
    ap.add_argument("--threads", type=int, default=None, help="cv2.setNumThreads (default: OpenCV's choice)")
    ap.add_argument("--warmup", type=int, default=10, help="frames excluded from stats")
    ap.add_argument("--save-dir", help="write annotated frames here (every --save-every frames)")
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args()

    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    hsv_ranges = HSV_PRESETS[args.hsv]
    all_methods = make_methods(hsv_ranges, args)
    methods = {m: all_methods[m] for m in args.methods.split(",")}
    print(f"OpenCV {cv2.__version__}, threads {cv2.getNumThreads()}, numpy {np.__version__}")

    if args.images:
        paths = sorted(glob.glob(args.images))
        if not paths:
            raise SystemExit(f"no images match {args.images!r}")
        imgs = [cv2.imread(p) for p in paths]
        print(f"\n=== images: {len(imgs)} frames, {imgs[0].shape[1]}x{imgs[0].shape[0]} ===")
        recs = run_sequence(((im, None) for im in imgs), methods, min(args.warmup, len(imgs) // 2),
                            args.save_dir, args.save_every)
        for name, rec in recs.items():
            report(name, rec)

    elif args.camera:
        from picamera2 import Picamera2  # Pi only
        picam2 = Picamera2()
        config = picam2.create_preview_configuration(
            main={"size": SIZE, "format": "RGB888"},
            sensor={"output_size": SIZE, "bit_depth": 10})
        picam2.configure(config)
        picam2.start()
        time.sleep(0.5)
        cap_t = []

        def frames():
            for _ in range(args.camera):
                t = time.perf_counter()
                img = picam2.capture_array("main")
                cap_t.append(time.perf_counter() - t)
                yield img, None

        print(f"\n=== camera: {args.camera} frames ===")
        recs = run_sequence(frames(), methods, args.warmup, args.save_dir, args.save_every)
        picam2.stop()
        m, p50, p95, mx = stats_ms(cap_t[args.warmup:])
        print(f"  capture ms  mean {m:.3f}  p50 {p50:.3f}  p95 {p95:.3f}  max {mx:.3f}"
              "  (blocking wait for the next frame, so it bounds the frame rate)")
        for name, rec in recs.items():
            report(name, rec)

    else:
        for scen in args.scenarios.split(","):
            scene = SyntheticScene(scen, args.frames, radius=args.radius)
            print(f"\n=== synthetic '{scen}': {args.frames} frames, {SIZE[0]}x{SIZE[1]}, r={args.radius:g} px ===")
            sd = os.path.join(args.save_dir, scen) if args.save_dir else None
            if sd:
                os.makedirs(sd, exist_ok=True)
            recs = run_sequence((scene.frame(i) for i in range(args.frames)), methods,
                                args.warmup, sd, args.save_every)
            for name, rec in recs.items():
                report(name, rec, args.radius)


if __name__ == "__main__":
    main()

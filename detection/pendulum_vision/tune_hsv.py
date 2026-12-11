"""Live HSV tuning with exactly the pipeline's camera setup and ball tracker.

    cd detection
    python -m pendulum_vision.tune_hsv --config config.yaml

Uses config.yaml's camera section (fps, controls, resolution) via open_source and
the bob section via SphereBob, so what you see here is what the pipeline sees.
Trackbars edit the first bob.hsv_ranges entry live.

Keys: q quit, p print the hsv_ranges line for config.yaml, r reset tracker,
      m toggle mask / masked-colour view.
"""

import argparse

import cv2
import numpy as np

from .bob import SphereBob
from .camera import open_source
from .config import load_config

WIN = "tune_hsv"
BARS = [("H lo", 179), ("S lo", 255), ("V lo", 255), ("H hi", 179), ("S hi", 255), ("V hi", 255)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="override camera.source")
    ap.add_argument("--show-fps", type=float, default=30.0,
                    help="display rate; every frame is still tracked so ROI prediction behaves as in the pipeline")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    src, _ = open_source(cfg, args.source)
    bob = SphereBob(cfg.bob, src.K, src.D)
    tracker = bob.tracker
    if len(tracker.hsv_ranges) > 1:
        print("note: only the first hsv_ranges entry is tunable here; the others stay active")
    if hasattr(src, "picam2"):
        md = src.picam2.capture_metadata()
        print(f"camera: ExposureTime {md.get('ExposureTime')} us, AnalogueGain {md.get('AnalogueGain'):.2f}, "
              f"ColourGains {md.get('ColourGains')}")

    lo, hi = tracker.hsv_ranges[0]
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for (name, vmax), val in zip(BARS, list(lo) + list(hi)):
        cv2.createTrackbar(name, WIN, int(val), vmax, lambda _: None)

    show_every = max(1, int(round(1.0 / (src.frame_interval * args.show_fps))))
    masked_colour = True
    n = 0
    radii = []
    try:
        while True:
            fr = src.read()
            if fr is None:
                break
            _, frame = fr
            v = [cv2.getTrackbarPos(name, WIN) for name, _ in BARS]
            tracker.hsv_ranges[0] = (np.array(v[:3], np.uint8), np.array(v[3:], np.uint8))
            c = tracker.update(frame)
            if c is not None:
                radii.append(c.r)
            n += 1
            if n % show_every:
                continue

            mask = tracker._mask(frame)  # same mask the tracker thresholds
            view = cv2.bitwise_and(frame, frame, mask=mask) if masked_colour else cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            img = frame.copy()
            if tracker.last_roi is not None:
                x0, y0, x1, y1 = tracker.last_roi
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 1)
            if c is not None:
                cv2.circle(img, (int(round(c.cx)), int(round(c.cy))), int(round(c.r)), (255, 255, 255), 2)
                r = np.asarray(radii[-120:])
                txt = f"{c.mode} cov {c.coverage:.2f} r {c.r:.1f} (std {r.std():.2f} over {len(r)})"
            else:
                txt = "no ball"
                radii.clear()
            cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(WIN, np.hstack((img, view)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                tracker.reset()
                radii.clear()
            if key == ord("m"):
                masked_colour = not masked_colour
            if key == ord("p"):
                print(f"    - [[{v[0]}, {v[1]}, {v[2]}], [{v[3]}, {v[4]}, {v[5]}]]")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

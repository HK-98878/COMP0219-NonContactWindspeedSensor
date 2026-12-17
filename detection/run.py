# This script doesnt run 120fps (because undistort is too slow) 
# but uses a sensor mode compatible with 120

from picamera2 import Picamera2
from libcamera import ColorSpace
import cv2
import time
import numpy as np
import math

from ball_tracker import BallTracker

def compute_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([15, 180, 120]), # 0
        np.array([30, 255, 255])  # 80
    )

    return mask
def detect_contours(image):
    mask = compute_mask(image)
    contours, _ = cv2.findContours(
            mask, # binary image created before
            cv2.RETR_EXTERNAL, # retrieve only the outermost contours of objects - returns only outer boundary
            cv2.CHAIN_APPROX_SIMPLE # how OpenCV stores the points describing the contour (compresses straight segments by keeping their endpoints)
        )
    return contours

picam2 = Picamera2()

c = np.load("calibration_fisheye.npz") # Full res calibration data
K    = c["K"]                    # 3x3 camera matrix (full-res pixels)
D    = c["D"]                    # 4x1 fisheye coeffs k1..k4
size = (1332, 990)               # Cropped region for 120 fps-compatibility

config = picam2.create_preview_configuration(
    main={"size": size, "format": "RGB888"},
    sensor = {"output_size": size, "bit_depth": 10},
    controls = dict(
        ExposureTime=4000,
        AnalogueGain=40.0,
        AwbEnable=False,
        ColourGains=[2.310401439666748, 2.183934450149536])
)
picam2.configure(config)
picam2.start(); time.sleep(0.5)

x0, y0, w, h = picam2.capture_metadata()["ScalerCrop"]   # full-sensor coordinates
print(x0, y0, w, h)

# Recalc K
sx, sy = size[0] / w, size[1] / h
K2 = K.copy()
K2[0, 0] *= sx;  K2[1, 1] *= sy          # fx, fy
K2[0, 2] = (K[0, 2] - x0) * sx           # cx
K2[1, 2] = (K[1, 2] - y0) * sy           # cy

# Calculate these once
newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K2, D, size, np.eye(3), balance=1.0)
m1, m2 = cv2.fisheye.initUndistortRectifyMap(K2, D, np.eye(3), newK, size, cv2.CV_16SC2)

# ROI tracking + RANSAC circle fit (see ball_tracker.py). Set r_min / r_max to the
# ball's expected pixel radius range once known - it makes acquisition more robust.
tracker = BallTracker("orange", r_min=50, r_max=200)

print("Sensor opened. Press 'q' to quit.")
mask_mode = False
contour_mode = False
detect = False
while True:
    main = picam2.capture_array("main")
    if(detect):
        out = tracker.update(main)
        roi = tracker.last_roi
        cv2.rectangle(main, roi[:2], (roi[2] - 1, roi[3] - 1), (255, 255, 0), 1)
        if out is not None:
            cv2.circle(
                main,
                (int(round(out.cx)),int(round(out.cy))),
                int(round(out.r)),
                (255, 255, 255),
                2
            )
            cv2.putText(main, f"{out.mode} cov {out.coverage:.2f} {tracker.last_timings['total']*1e3:.2f}ms",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    else:
        if(mask_mode):
            mask = compute_mask(main)
            main = cv2.bitwise_and(main, main, mask=mask)
        if(contour_mode):
            contours = detect_contours(main)
            cv2.drawContours(main, contours, -1, (0, 255, 0), 2)

    # Apply undistortion
    # start = time.time()
    undistorted_img = cv2.remap(main, m1, m2, cv2.INTER_LINEAR)
    # print(f"dt: {time.time() - start}")
    cv2.imshow("Preview", undistorted_img)
   
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('m'):
        mask_mode = not mask_mode
    if key == ord('d'):
        detect = not detect
        tracker.reset()
    if key == ord('c'):
        contour_mode = not contour_mode

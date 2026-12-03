# This script doesnt run 120fps (because undistort is too slow) 
# but uses a sensor mode compatible with 120

from picamera2 import Picamera2
from libcamera import ColorSpace
import cv2
import time
import numpy as np
import math

def compute_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([0, 120, 120]),
        np.array([80, 255, 255])
    )

    return mask
def detect_circle(image):
    mask = compute_mask(image)
    contours, _ = cv2.findContours(
        mask, # binary image created before
        cv2.RETR_EXTERNAL, # retrieve only the outermost contours of objects - returns only outer boundary
        cv2.CHAIN_APPROX_SIMPLE # how OpenCV stores the points describing the contour (compresses straight segments by keeping their endpoints)
    )

    if not contours:
        return None

    # keeps biggest contour
    contour = max(contours, key=cv2.contourArea)

    # func that finds the smallest circle that completely encloses the detected contour & returns (x,y) of circle center + radius
    return cv2.minEnclosingCircle(contour)

def detect_contours(image):
    mask = compute_mask(image)
    contours, _ = cv2.findContours(
            mask, # binary image created before
            cv2.RETR_EXTERNAL, # retrieve only the outermost contours of objects - returns only outer boundary
            cv2.CHAIN_APPROX_SIMPLE # how OpenCV stores the points describing the contour (compresses straight segments by keeping their endpoints)
        )
    return contours

picam2 = Picamera2()

import numpy as np
c = np.load("calibration_fisheye.npz") # Full res calibration data
K    = c["K"]                    # 3x3 camera matrix (full-res pixels)
D    = c["D"]                    # 4x1 fisheye coeffs k1..k4
size = (1332, 990)               # Cropped region for 120 fps-compatibility

config = picam2.create_preview_configuration(
    main={"size": size, "format": "RGB888"},
    sensor = {"output_size": size, "bit_depth": 10}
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

print("Sensor opened. Press 'q' to quit.")
mask_mode = False
contour_mode = False
detect = False
while True:
    main = picam2.capture_array("main")
    if(detect):
        out = detect_circle(main)
        if out is not None:
            (x, y), radius = out
            cv2.circle(
                main,
                (int(round(x)),int(round(y))),
                int(round(radius)),
                (255, 255, 255),
                2
            )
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
    if key == ord('c'):
        contour_mode = not contour_mode

# This script doesnt run 120fps (because undistort is too slow) 
# but uses a sensor mode compatible with 120

from picamera2 import Picamera2
import cv2, time
import numpy as np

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
while True:
    main = picam2.capture_array("main")

    # Apply undistortion
    # start = time.time()
    undistorted_img = cv2.remap(main, m1, m2, cv2.INTER_LINEAR)
    # print(f"dt: {time.time() - start}")
    cv2.imshow("Preview", undistorted_img)
   
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# 2_still_capture_and_info.py
from picamera2 import Picamera2
import cv2, time

picam2 = Picamera2()

# e.g. choose still (full-res) or specify a size explicitly:

config = picam2.create_preview_configuration(
    main={"size": (4056, 3040), "format": "RGB888"},
    lores={"size": (480, 270), "format": "YUV420"}
)
picam2.configure(config)
lw, lh = picam2.camera_configuration()["lores"]["size"]
picam2.start(); time.sleep(0.5)

print("Sensor opened. Press 'q' to quit.")
while True:
    yuv = picam2.capture_array("lores")
    y = yuv[:lh, :lw]                   # luminance (brightness) plane of the YUV420 image
    small = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
    cv2.imshow("Preview", small)
   
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
      frame = picam2.capture_array("main")
      name = f"images/{time.time()}.jpg"
      cv2.imwrite(name, frame)
      print(f"Saved {name} with shape", frame.shape)

picam2.stop()

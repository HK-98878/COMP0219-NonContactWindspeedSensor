"""Step-by-step check of the live-camera path, to locate crashes (e.g. segfaults) on the Pi.

    cd detection
    python -m pendulum_vision.diagnose                  # same import order as calibrate_rig/run
    python -m pendulum_vision.diagnose --picamera-first # import picamera2 before cv2 (as detection/run.py)
    python -m pendulum_vision.diagnose --preview-config # use create_preview_configuration + capture_array

Each step prints before it starts, so the last "-> ..." line before a crash names
the step that crashed; faulthandler prints the Python stack on a segfault.
"""

import faulthandler
import sys

faulthandler.enable()


def step(msg):
    print(f"-> {msg}", flush=True)


def main():
    picamera_first = "--picamera-first" in sys.argv
    preview = "--preview-config" in sys.argv
    cfg_path = "config.yaml"
    for i, a in enumerate(sys.argv):
        if a == "--config":
            cfg_path = sys.argv[i + 1]

    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    if picamera_first:
        step("import picamera2")
        from picamera2 import Picamera2
    step("import numpy")
    import numpy as np
    print(f"   numpy {np.__version__} ({np.__file__})", flush=True)
    step("import cv2")
    import cv2
    print(f"   cv2 {cv2.__version__} ({cv2.__file__})", flush=True)
    print(f"   cv2.aruco.ArucoDetector: {hasattr(cv2.aruco, 'ArucoDetector')}", flush=True)
    if not picamera_first:
        step("import picamera2")
        from picamera2 import Picamera2
    import picamera2
    print(f"   picamera2 {getattr(picamera2, '__version__', '?')} ({picamera2.__file__})", flush=True)

    step("load config + intrinsics")
    from pendulum_vision.config import load_config
    from pendulum_vision.camera import crop_intrinsics, load_intrinsics
    cfg = load_config(cfg_path)
    intr = load_intrinsics(cfg.resolve(cfg.camera.calibration_file))
    size = tuple(cfg.camera.resolution)

    step("Picamera2()")
    picam2 = Picamera2()
    if preview:
        step("create_preview_configuration + configure")
        config = picam2.create_preview_configuration(main={"size": size, "format": "RGB888"},
                                                     sensor={"output_size": size, "bit_depth": 10})
    else:
        step("create_video_configuration(buffer_count=6) + configure")
        config = picam2.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                   sensor={"output_size": size, "bit_depth": 10},
                                                   buffer_count=6)
    picam2.configure(config)
    if cfg.camera.controls:
        step(f"set_controls({cfg.camera.controls})")
        picam2.set_controls(cfg.camera.controls)
    step("start")
    picam2.start()
    import time
    time.sleep(0.5)
    step("capture_metadata (ScalerCrop)")
    crop = tuple(picam2.capture_metadata()["ScalerCrop"])
    print(f"   ScalerCrop {crop}", flush=True)
    K = crop_intrinsics(intr["K"], cfg.camera.scaler_crop or crop, size)
    D = intr["D"]

    if preview:
        step("capture_array x10")
        frames = [picam2.capture_array("main") for _ in range(10)]
    else:
        step("capture_request / make_array / release x10")
        frames = []
        for _ in range(10):
            req = picam2.capture_request()
            frames.append(req.make_array("main"))
            _ = req.get_metadata().get("SensorTimestamp")
            req.release()
    f = frames[-1]
    print(f"   frame {f.shape} {f.dtype} contiguous={f.flags['C_CONTIGUOUS']}", flush=True)

    step("cvtColor BGR2GRAY")
    grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    step("build board + ArUco detector")
    from pendulum_vision.board import BoardDetector
    bd = BoardDetector(cfg)
    step("detectMarkers")
    corners, ids, _ = bd.detector.detectMarkers(grey)
    print(f"   ids found: {None if ids is None else np.asarray(ids).ravel().tolist()}", flush=True)
    step("BoardDetector.detect (matchImagePoints)")
    det = bd.detect(f)
    print(f"   board detection: {'none' if det is None else f'{len(det[0])} corners, ids {det[2]}'}", flush=True)
    if det is not None:
        step("fisheye undistortPoints + solvePnP")
        from pendulum_vision.pose import solve_pose
        p = solve_pose(det[0], det[1], K, D)
        print(f"   pose reproj {p.reproj_px:.3f} px, distance {np.linalg.norm(p.tvec):.1f} mm", flush=True)

    step("BallTracker + sphere_centre_ray")
    from pendulum_vision.bob import SphereBob
    bob = SphereBob(cfg.bob, K, D)
    o = None
    for fr in frames:
        o = bob.locate(fr)
    print(f"   ball: {'not found' if o is None else f'({o.cx:.1f}, {o.cy:.1f}) r {o.r:.1f}px'}", flush=True)

    step("stop camera")
    picam2.stop()
    print("all steps OK", flush=True)


if __name__ == "__main__":
    main()

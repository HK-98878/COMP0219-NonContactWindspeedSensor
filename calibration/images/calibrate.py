"""
Camera calibration from chessboard images, then undistortion of those images.

Usage:
    python calibrate.py batch1
    python calibrate.py batch2 --alpha 0      # crop to valid pixels only

Board: 5 x 8 squares -> 4 x 7 inner corners, 34 mm squares.

Runs both the standard OpenCV model (rational, k1..k6 + p1,p2) and the fisheye
model, prints overall and per-image reprojection errors for each, saves the
parameters and writes undistorted images to:
    outputs/<batch>/standard/
    outputs/<batch>/fisheye/
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

PATTERN = (7, 4)          # inner corners per row, per column
SQUARE_MM = 34.0
DETECT_WIDTH = 1200       # downscale width used for initial corner detection

HERE = os.path.dirname(os.path.abspath(__file__))


def board_object_points():
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM
    return objp


def find_corners(gray):
    """Detect on a downscaled copy (fast), then refine at full resolution."""
    scale = DETECT_WIDTH / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(small, PATTERN, flags)
    if not found:
        # Sector-based detector is more robust to strong distortion / blur
        found, corners = cv2.findChessboardCornersSB(
            small, PATTERN, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    if not found:
        return None

    corners = (corners / scale).astype(np.float32)
    # Search window scaled to roughly a few pixels in the small image
    win = max(5, int(round(4 / scale)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return corners.astype(np.float64)


def per_image_errors(objpoints, imgpoints, project):
    """project(i) -> projected points (N,2). Returns per-image RMS in pixels."""
    errs = []
    for i, (objp, imgp) in enumerate(zip(objpoints, imgpoints)):
        proj = project(i).reshape(-1, 2)
        d = imgp.reshape(-1, 2) - proj
        errs.append(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))
    return np.array(errs)


def calibrate_standard(objpoints, imgpoints, size):
    flags = cv2.CALIB_RATIONAL_MODEL
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        [o.astype(np.float32) for o in objpoints],
        [p.astype(np.float32) for p in imgpoints],
        size, None, None, flags=flags)
    errs = per_image_errors(
        objpoints, imgpoints,
        lambda i: cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, D)[0])
    return rms, K, D, errs


def calibrate_fisheye(objpoints, imgpoints, size):
    obj = [o.reshape(-1, 1, 3) for o in objpoints]
    img = [p.reshape(-1, 1, 2) for p in imgpoints]
    K = np.zeros((3, 3))
    D = np.zeros((4, 1))
    flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        obj, img, size, K, D, flags=flags, criteria=criteria)
    errs = per_image_errors(
        objpoints, imgpoints,
        lambda i: cv2.fisheye.projectPoints(obj[i], rvecs[i], tvecs[i], K, D)[0])
    return rms, K, D, errs


def undistort_maps(model, K, D, size, alpha):
    if model == "standard":
        newK, _ = cv2.getOptimalNewCameraMatrix(K, D, size, alpha, size)
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, size, cv2.CV_16SC2)
    else:
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, size, np.eye(3), balance=alpha)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), newK, size, cv2.CV_16SC2)
    return newK, m1, m2


def save_params(path_base, model, rms, K, D, newK, size, alpha, names, errs):
    np.savez(path_base + ".npz", model=model, rms=rms, K=K, D=D, newK=newK,
             image_size=np.array(size), alpha=alpha,
             image_names=np.array(names), per_image_rms=errs)
    fs = cv2.FileStorage(path_base + ".yaml", cv2.FILE_STORAGE_WRITE)
    fs.write("model", model)
    fs.write("image_width", size[0])
    fs.write("image_height", size[1])
    fs.write("rms", float(rms))
    fs.write("camera_matrix", K)
    fs.write("dist_coeffs", D)
    fs.write("alpha", float(alpha))
    fs.write("new_camera_matrix", newK)
    fs.release()


def print_report(model, rms, K, D, names, errs):
    print(f"\n=== {model.upper()} model ===")
    print(f"Overall RMS reprojection error: {rms:.4f} px")
    print("Camera matrix K:\n", np.array2string(K, precision=3, suppress_small=True))
    print("Distortion coeffs:", np.array2string(D.ravel(), precision=5))
    print("Per-image RMS error (px):")
    mean = errs.mean()
    for n, e in zip(names, errs):
        flag = "   <-- high" if e > 2 * mean else ""
        print(f"  {n:32s} {e:8.4f}{flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", help="folder of calibration images, e.g. batch1")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="0 = crop to valid pixels, 1 = keep all pixels (default 1). "
                         "For fisheye this is used as the 'balance' parameter.")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"),
                    help="output root folder (default ./outputs)")
    args = ap.parse_args()

    batch_dir = args.batch if os.path.isabs(args.batch) else os.path.join(HERE, args.batch)
    batch_name = os.path.basename(os.path.normpath(batch_dir))
    paths = sorted(glob.glob(os.path.join(batch_dir, "*.jpg")) +
                   glob.glob(os.path.join(batch_dir, "*.png")))
    if not paths:
        sys.exit(f"No images found in {batch_dir}")

    objp = board_object_points()
    objpoints, imgpoints, used, size = [], [], [], None

    print(f"Detecting {PATTERN[0]}x{PATTERN[1]} corners in {len(paths)} images from {batch_name}...")
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"  {os.path.basename(p)}: could not read, skipped")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = (gray.shape[1], gray.shape[0])
        if size is None:
            size = s
        elif s != size:
            print(f"  {os.path.basename(p)}: size {s} != {size}, skipped")
            continue
        corners = find_corners(gray)
        if corners is None:
            print(f"  {os.path.basename(p)}: board NOT found, skipped")
            continue
        objpoints.append(objp)
        imgpoints.append(corners)
        used.append(os.path.basename(p))
        print(f"  {os.path.basename(p)}: ok")

    if len(used) < 3:
        sys.exit("Need at least 3 images with a detected board to calibrate.")
    print(f"Using {len(used)}/{len(paths)} images, image size {size[0]}x{size[1]}")

    results = {}
    results["standard"] = calibrate_standard(objpoints, imgpoints, size)
    try:
        results["fisheye"] = calibrate_fisheye(objpoints, imgpoints, size)
    except cv2.error as e:
        print(f"\nFisheye calibration failed: {e}")

    for model, (rms, K, D, errs) in results.items():
        print_report(model, rms, K, D, used, errs)

        out_dir = os.path.join(args.out, batch_name, model)
        os.makedirs(out_dir, exist_ok=True)
        newK, m1, m2 = undistort_maps(model, K, D, size, args.alpha)
        save_params(os.path.join(args.out, batch_name, f"calibration_{model}"),
                    model, rms, K, D, newK, size, args.alpha, used, errs)

        for p in paths:
            img = cv2.imread(p)
            if img is None or (img.shape[1], img.shape[0]) != size:
                continue
            und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), und)
        print(f"Undistorted images written to {out_dir}")

    if len(results) == 2:
        print("\n=== Comparison ===")
        for model, (rms, _, _, errs) in results.items():
            print(f"  {model:9s} RMS {rms:.4f} px   (per-image mean {errs.mean():.4f}, "
                  f"max {errs.max():.4f})")
        best = min(results, key=lambda m: results[m][0])
        print(f"  Lower reprojection error: {best}")


if __name__ == "__main__":
    main()

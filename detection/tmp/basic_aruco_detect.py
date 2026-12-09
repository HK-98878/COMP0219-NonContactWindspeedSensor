"""Detect the ArUco grid board printed from https://arucogrid.com

Board: 1 x 2 markers, 20mm markers,
       100mm separation, dictionary 4x4_50.
IDs run across each row, from 0 to 1.
Print at 100% scale, then measure the ruler on the sheet before you trust a result.
Needs OpenCV 4.7 or newer.
"""
import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKERS_X = 1
MARKERS_Y = 2
MARKER_LENGTH = 0.02       # metres
MARKER_SEPARATION = 0.1   # metres
FIRST_ID = 0

ids = np.arange(FIRST_ID, FIRST_ID + MARKERS_X * MARKERS_Y, dtype=np.int32)
board = cv2.aruco.GridBoard(
    (MARKERS_X, MARKERS_Y), MARKER_LENGTH, MARKER_SEPARATION, DICTIONARY, ids)

detector_params = cv2.aruco.DetectorParameters()
detector_params.markerBorderBits = 1
detector = cv2.aruco.ArucoDetector(DICTIONARY, detector_params)


def estimate_pose(grey, camera_matrix, dist_coeffs):
    """Return the rotation and translation of the board, or None."""
    corners, found_ids, _ = detector.detectMarkers(grey)
    if found_ids is None or len(found_ids) < 4:
        return None

    object_points, image_points = board.matchImagePoints(corners, found_ids)
    if object_points is None or len(object_points) < 8:
        return None

    found, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, dist_coeffs)
    return (rvec, tvec) if found else None

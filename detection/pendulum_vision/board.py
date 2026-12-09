"""Build the marker board from config (explicit object points) and detect it."""

import cv2
import numpy as np

_REFINE = {
    "none": "CORNER_REFINE_NONE",
    "subpix": "CORNER_REFINE_SUBPIX",
    "contour": "CORNER_REFINE_CONTOUR",
    "apriltag": "CORNER_REFINE_APRILTAG",
}


def marker_object_points(m):
    """TL, TR, BR, BL in the board frame (+X right, +Y down, Z = 0), mm."""
    x, y = m.top_left
    s = m.side
    return np.array([[x, y, 0], [x + s, y, 0], [x + s, y + s, 0], [x, y + s, 0]], np.float32)


def get_dictionary(name):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def build_board(cfg):
    dictionary = get_dictionary(cfg.aruco.dictionary)
    obj = [marker_object_points(m) for m in cfg.markers]
    ids = np.array([m.id for m in cfg.markers], np.int32)
    return cv2.aruco.Board(obj, dictionary, ids)


def make_detector(cfg):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = getattr(cv2.aruco, _REFINE[cfg.aruco.corner_refinement])
    params.detectInvertedMarker = bool(cfg.aruco.detect_inverted)
    params.markerBorderBits = int(cfg.aruco.marker_border_bits)
    return cv2.aruco.ArucoDetector(get_dictionary(cfg.aruco.dictionary), params)


class BoardDetector:
    """Detects the configured board markers; ignores other ids (e.g. a bob marker)."""

    def __init__(self, cfg):
        self.board = build_board(cfg)
        self.detector = make_detector(cfg)
        self.board_ids = set(int(m.id) for m in cfg.markers)
        self.min_markers = min(cfg.pose.min_markers, len(self.board_ids))

    def _detect_rois(self, frame, rois):
        """Detect inside each (x0, y0, x1, y1) box only; corners returned in full-frame pixels."""
        corners, ids = [], []
        for x0, y0, x1, y1 in rois:
            sub = frame[y0:y1, x0:x1]
            grey = sub if sub.ndim == 2 else cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            c, i, _ = self.detector.detectMarkers(grey)
            if i is not None and len(i):
                corners += [cc + np.array([x0, y0], np.float32) for cc in c]
                ids += np.asarray(i).reshape(-1).tolist()
        return corners, (np.array(ids, np.int32) if ids else None)

    def detect(self, frame, rois=None):
        """BGR or grey frame -> (obj (N,3) mm, img (N,2) px, ids) or None if too few markers.

        rois: optional list of (x0, y0, x1, y1) search boxes (e.g. around where the
        markers are expected); much cheaper than searching the full frame.
        """
        if rois:
            corners, ids = self._detect_rois(frame, rois)
        else:
            grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(grey)
        if ids is None or len(ids) == 0:
            return None
        ids = np.asarray(ids).reshape(-1)   # (N,1) in OpenCV 4.x, (N,) in 5.x
        keep = [i for i, v in enumerate(ids) if int(v) in self.board_ids]
        # each id once only (a duplicate detection would mean a misread)
        found = [int(ids[i]) for i in keep]
        if len(set(found)) != len(found) or len(keep) < self.min_markers:
            return None
        corners = [corners[i] for i in keep]
        obj, img = self.board.matchImagePoints(corners, ids[keep].reshape(-1, 1).astype(np.int32))
        if obj is None or len(obj) < 4 * self.min_markers:
            return None
        return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64), found

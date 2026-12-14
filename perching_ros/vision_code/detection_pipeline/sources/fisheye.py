"""Fisheye undistortion (OpenCV fisheye model).

calibrate_camera.py writes the calibration file; the camera source loads it here
and corrects every frame.
"""
from pathlib import Path

import cv2
import numpy as np

ECON_CALIB_PATH = Path(__file__).resolve().parent.parent / "config" / "econ_fisheye.npz"


def _check_edges(K, D, size):
    """Raise if the model can't be inverted at the middle of each image edge.

    A fit from shots that never reached the edges can fold over before them, and OpenCV
    then silently returns a zero focal length (blank corrected frames).
    """
    w, h = size
    edges = np.array([[[w / 2, 0], [w, h / 2], [w / 2, h], [0, h / 2]]], np.float64)
    back = cv2.fisheye.distortPoints(cv2.fisheye.undistortPoints(edges, K, D), K, D)
    if not np.all(np.abs(back - edges) < 1.0):
        raise ValueError("fisheye model is invalid at the image edges; recalibrate with more "
                         "shots that have the board at the edges and corners")


class FisheyeUndistorter:
    """Corrects frames of one fixed size. The remap tables are built once.

    balance: 0 = crop to valid pixels, 1 = keep the whole field of view (black edges).
    new_K is the pinhole camera matrix of the CORRECTED image (no distortion left):
    anything that turns its pixels into angles must use new_K, not K.
    """

    def __init__(self, K, D, size, balance=0.0):
        self.size = tuple(int(x) for x in size)  # (width, height)
        _check_edges(K, D, self.size)
        self.new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, self.size, np.eye(3), balance=balance)
        self._map1, self._map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), self.new_K, self.size, cv2.CV_16SC2)

    @classmethod
    def load(cls, path, balance=0.0):
        with np.load(path) as d:
            return cls(d["K"], d["D"], d["size"], balance)

    def __call__(self, frame):
        return cv2.remap(frame, self._map1, self._map2, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def maps(self):
        return self._map1, self._map2

    def intrinsics(self):
        """(fx, fy, cx, cy) of the corrected image."""
        k = self.new_K
        return float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])

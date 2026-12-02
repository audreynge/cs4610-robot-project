"""Save what a detector saw, about once a second, so robot runs can be checked afterwards (no ROS).

The robot usually runs without a screen, so litter/debug_image is rarely watched. Each
snapshot is named after the image's timestamp (Unix seconds, like the ROS log lines), so a
"refine failed" or "no detections under the gripper" line can be matched to what the camera
saw at that moment. Only the newest `keep` files are kept.
"""

from __future__ import annotations

import os

import cv2
import numpy as np


class SnapshotSaver:
    def __init__(self, directory: str, period: float = 1.0, keep: int = 100):
        self._dir = directory
        self._period = period
        self._keep = keep
        self._last = None
        os.makedirs(directory, exist_ok=True)

    def maybe_save(self, image_bgr: np.ndarray, stamp: float) -> str | None:
        """Write the image if `period` s have passed since the last one; returns its path."""
        if self._last is not None and stamp - self._last < self._period:
            return None
        self._last = stamp
        path = os.path.join(self._dir, f"{stamp:.1f}.jpg")
        cv2.imwrite(path, image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self._prune()
        return path

    def _prune(self) -> None:
        names = sorted((n for n in os.listdir(self._dir) if n.endswith(".jpg")),
                       key=lambda n: float(n[:-4]))
        for name in names[:-self._keep]:
            os.remove(os.path.join(self._dir, name))

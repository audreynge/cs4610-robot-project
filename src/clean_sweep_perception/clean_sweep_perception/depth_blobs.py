"""Find things sticking up from the floor in a depth image, with no trained model (no ROS).

The wrist detector sees nothing at close range (it logged "0 accepted, 0 rejected" on every
frame), so the grasp had no close-up measurement. Anything above the floor and below
`max_height` is a candidate, whatever it looks like. The boxes go through the same
`localize` and sanity checks as model detections.

shortcut: the gripper's own fingers also stick up from the floor and can show as a blob.
`max_height` and `min_depth` are the only filters; tune them on the robot if the log shows
a blob that is the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from clean_sweep_perception.geometry import Box, CameraModel, Transform


@dataclass(frozen=True)
class BlobParams:
    floor_margin: float = 0.02  # m; at or below this is floor (depth noise included)
    max_height: float = 0.25  # m; anything taller is the arm/gripper or a wall, not litter
    min_depth: float = 0.07  # m; D405 minimum range
    max_depth: float = 1.5  # m
    stride: int = 2  # use every n-th pixel
    min_pixels: int = 30  # blob area at that stride; smaller is noise


def find_blobs(depth: np.ndarray, camera: CameraModel, camera_to_base: Transform,
               params: BlobParams = BlobParams()) -> list[Box]:
    """Boxes (raw pixels) around each raised blob, largest first. `depth` is meters, 0 = no data."""
    s = params.stride
    d = depth[::s, ::s]
    v, u = np.mgrid[0:depth.shape[0]:s, 0:depth.shape[1]:s]
    z = camera_to_base.points(camera.rays(u.ravel(), v.ravel()) * d.reshape(-1, 1))[:, 2]
    z = z.reshape(d.shape)
    mask = ((d > params.min_depth) & (d < params.max_depth)
            & (z > params.floor_margin) & (z < params.max_height))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = [(int(area), Box(x * s, y * s, (x + w) * s, (y + h) * s))
             for x, y, w, h, area in stats[1:] if area >= params.min_pixels]
    return [box for _, box in sorted(blobs, key=lambda b: -b[0])]

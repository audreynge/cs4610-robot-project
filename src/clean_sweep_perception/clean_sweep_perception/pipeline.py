"""One camera frame in, located and checked litter out (no ROS).

    raw color -> upright -> detector -> crops -> classifier
              -> boxes back to raw pixels -> 3D localization -> sanity checks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from clean_sweep_perception.checks import rejection_reason
from clean_sweep_perception.depth_blobs import BlobParams, find_blobs
from clean_sweep_perception.geometry import (
    Box, CameraModel, Localization, LocalizerParams, Transform, localize,
)
from clean_sweep_perception.image_rotation import box_to_raw, rotate_upright


BLOB_CONFIDENCE = 0.5  # reported for a depth blob, which has no model score
# Label of a depth blob, so consumers can tell it from a model detection: on a shiny floor
# blobs include reflections and the fingers, and one next to a held can read as "still on the
# floor" (pick15, 2026-12-04). Manipulation matches it (config.WRIST_BLOB_LABEL).
DEPTH_BLOB_LABEL = "depth_blob"


class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[tuple[Box, float]]: ...


class Classifier(Protocol):
    def classify(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]: ...


@dataclass(frozen=True)
class Detection:
    upright_box: Box  # in the upright image (for drawing)
    raw_box: Box  # in the raw image (for geometry)
    confidence: float
    label: str | None  # None when there is no classifier
    label_confidence: float


@dataclass(frozen=True)
class FrameResult:
    accepted: list[tuple[Detection, Localization]]
    rejected: list[tuple[Detection, str]]  # with the reason
    upright_image: np.ndarray


class LitterPerception:
    def __init__(self, detector: Detector, classifier: Classifier | None, rotation: str,
                 crop_padding: float = 0.1, localizer_params: LocalizerParams = LocalizerParams(),
                 top_down: bool = False, blob_params: BlobParams | None = None):
        """`crop_padding` must match the classifier dataset build (--pad, default 0.1).
        `top_down`: the camera looks straight down (see checks.rejection_reason).
        `blob_params`: when the model finds nothing, fall back to raised blobs in the depth
        image (see depth_blobs). Needs rotation "none", so the blob boxes are already raw."""
        if blob_params is not None and rotation != "none":
            raise ValueError("depth blobs need image_rotation 'none'")
        self._detector = detector
        self._classifier = classifier
        self._rotation = rotation
        self._crop_padding = crop_padding
        self._localizer_params = localizer_params
        self._top_down = top_down
        self._blob_params = blob_params

    def process(self, color_bgr: np.ndarray, depth_m: np.ndarray, camera: CameraModel,
                camera_to_base: Transform) -> FrameResult:
        upright = rotate_upright(color_bgr, self._rotation)
        accepted, rejected = [], []
        found = self.detect_and_label(upright)
        if not found and self._blob_params is not None:
            blobs = find_blobs(depth_m, camera, camera_to_base, self._blob_params)
            found = [(box, BLOB_CONFIDENCE, DEPTH_BLOB_LABEL, 0.0) for box in blobs]
        for box, confidence, label, label_confidence in found:
            detection = Detection(box, box_to_raw(box, self._rotation, color_bgr.shape),
                                  confidence, label, label_confidence)
            localization = localize(detection.raw_box, depth_m, camera, camera_to_base,
                                    self._localizer_params)
            if localization is None:
                rejected.append((detection, "cannot place on the floor"))
            elif reason := rejection_reason(localization, label, self._top_down):
                rejected.append((detection, reason))
            else:
                accepted.append((detection, localization))
        return FrameResult(accepted, rejected, upright)

    def detect_and_label(self, upright_bgr: np.ndarray) -> list[tuple[Box, float, str | None, float]]:
        """The 2D half of `process`: (box, detection confidence, label, label confidence) per detection."""
        detections = self._detector.detect(upright_bgr)
        labels = self._classify(upright_bgr, [box for box, _ in detections])
        return [(box, confidence, label, label_confidence)
                for (box, confidence), (label, label_confidence) in zip(detections, labels)]

    def _classify(self, image: np.ndarray, boxes: list[Box]) -> list[tuple[str | None, float]]:
        if self._classifier is None or not boxes:
            return [(None, 0.0)] * len(boxes)
        return self._classifier.classify([self._crop(image, box) for box in boxes])

    def _crop(self, image: np.ndarray, box: Box) -> np.ndarray:
        pad_x = (box.x2 - box.x1) * self._crop_padding
        pad_y = (box.y2 - box.y1) * self._crop_padding
        h, w = image.shape[:2]
        x1, y1 = max(0, round(box.x1 - pad_x)), max(0, round(box.y1 - pad_y))
        x2, y2 = min(w, round(box.x2 + pad_x)), min(h, round(box.y2 + pad_y))
        return image[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]

"""End-to-end frame processing with stand-in models on the synthetic camera."""

import numpy as np
import pytest

from clean_sweep_perception.depth_blobs import BlobParams
from clean_sweep_perception.geometry import Box, LocalizerParams, Transform
from clean_sweep_perception.image_rotation import rotate_upright
from clean_sweep_perception.pipeline import DEPTH_BLOB_LABEL, LitterPerception
from synthetic_scene import CAMERA, HEIGHT, WIDTH, can_at, head_camera, project_box, render_depth


class MaskDetector:
    """'Detects' every white blob: returns the upright box of the white pixels in channel 0."""

    def detect(self, image):
        ys, xs = np.nonzero(image[:, :, 0])
        if not len(xs):
            return []
        return [(Box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 0.9)]


class RecordingClassifier:
    def __init__(self, label):
        self.label, self.crops = label, []

    def classify(self, crops):
        self.crops += crops
        return [(self.label, 0.8)] * len(crops)


def sideways_camera() -> Transform:
    """Head camera rolled 90 deg like Stretch's: its raw image needs a cw90 turn to be upright."""
    return head_camera(rotation="cw90")


def raw_frame(pose, objects, obstacles=()):
    color = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for low, high in objects:
        box = project_box(pose, low, high)
        color[int(box.y1):int(np.ceil(box.y2)), int(box.x1):int(np.ceil(box.x2))] = 255
    return color, render_depth(pose, [*objects, *obstacles])


def test_sideways_camera_frame_is_detected_upright_and_located():
    pose = sideways_camera()
    can = can_at(1.1, 0.1)
    color, depth = raw_frame(pose, [can])
    classifier = RecordingClassifier("can")

    result = LitterPerception(MaskDetector(), classifier, "cw90").process(color, depth, CAMERA, pose)

    [(detection, loc)] = result.accepted
    assert detection.label == "can"
    assert loc.depth_valid
    np.testing.assert_allclose(loc.position[:2], [1.1, 0.1], atol=0.02)
    # The classifier saw an upright, non-empty crop of the white object.
    [crop] = classifier.crops
    assert crop.size and crop[:, :, 0].mean() > 128
    assert result.upright_image.shape == rotate_upright(color, "cw90").shape


def test_detection_on_a_table_is_rejected_with_reason():
    pose = sideways_camera()
    cup = can_at(1.05, 0.0, base_z=0.45)
    table = ((0.9, -0.5, 0.0), (1.5, 0.5, 0.45))
    color, depth = raw_frame(pose, [cup], obstacles=[table])

    result = LitterPerception(MaskDetector(), None, "cw90").process(color, depth, CAMERA, pose)

    assert result.accepted == []
    [(detection, reason)] = result.rejected
    assert detection.label is None
    assert "not on the floor" in reason


def test_no_detections_gives_empty_result():
    pose = head_camera()
    color = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    result = LitterPerception(MaskDetector(), None, "none").process(
        color, np.zeros((HEIGHT, WIDTH)), CAMERA, pose)
    assert result.accepted == [] and result.rejected == []


def test_upright_image_is_really_upright():
    """In the upright view, nearer floor objects appear lower and robot-left objects appear left."""
    pose = sideways_camera()
    detections = {}
    for name, can in {"near": can_at(0.9, 0.0), "far": can_at(1.5, 0.0), "left": can_at(1.2, 0.3)}.items():
        color, depth = raw_frame(pose, [can])
        [(detection, _)] = LitterPerception(MaskDetector(), None, "cw90").process(
            color, depth, CAMERA, pose).accepted
        detections[name] = detection.upright_box
    assert detections["near"].y1 > detections["far"].y1
    assert detections["left"].x2 < WIDTH and detections["left"].x1 < detections["near"].x1


def wrist_camera(x, y, z) -> Transform:
    """Gripper camera looking straight down from z, as on a top grasp."""
    return Transform(head_camera(height=z, pitch_deg=89.9).rotation, np.array([x, y, z]))


def test_top_down_camera_accepts_an_upright_bottle_and_finds_its_center():
    """Regression (robot): from above only the top shows, so the on-floor check rejected it."""
    pose = wrist_camera(0.0, -0.55, 0.5)
    bottle = can_at(0.04, -0.52, size=0.07, height=0.17)
    color, depth = raw_frame(pose, [bottle])
    head_rules = LitterPerception(MaskDetector(), None, "none").process(color, depth, CAMERA, pose)
    assert not head_rules.accepted and "not on the floor" in head_rules.rejected[0][1]

    result = LitterPerception(MaskDetector(), None, "none", top_down=True).process(
        color, depth, CAMERA, pose)
    [(_, loc)] = result.accepted
    np.testing.assert_allclose(loc.position[:2], [0.04, -0.52], atol=0.005)
    assert loc.height == pytest.approx(0.17, abs=0.01)


def test_top_down_camera_accepts_an_object_held_up_in_the_gripper():
    pose = wrist_camera(0.0, -0.55, 0.6)
    held = can_at(0.0, -0.55, base_z=0.33, size=0.07, height=0.17)   # top at 0.50 m
    color, depth = raw_frame(pose, [held])
    d405 = LocalizerParams(min_depth=0.07)   # it's 10 cm from the camera: D435i limits drop it
    [(_, loc)] = LitterPerception(MaskDetector(), None, "none", localizer_params=d405,
                                  top_down=True).process(color, depth, CAMERA, pose).accepted
    assert loc.height > 0.4   # measures tall: the pick reads that as "in the gripper"


def test_top_down_camera_rejects_a_detection_without_depth():
    """Regression (robot): a robot part too close for depth was accepted via the floor fallback."""
    pose = wrist_camera(0.0, -0.55, 0.5)
    color, depth = raw_frame(pose, [can_at(0.04, -0.52, size=0.07, height=0.17)])
    depth[:] = 0.0
    result = LitterPerception(MaskDetector(), None, "none", top_down=True).process(
        color, depth, CAMERA, pose)
    assert not result.accepted and "no depth" in result.rejected[0][1]


BLOBS = BlobParams(max_depth=4.0)  # the test camera is 1.6 m from the can; the wrist camera is within 0.5 m


class NothingDetector:
    def detect(self, image):
        return []


def test_depth_blob_fallback_finds_an_object_the_model_missed():
    pose = head_camera()
    can = can_at(1.1, 0.1)
    color, depth = raw_frame(pose, [can])

    result = LitterPerception(NothingDetector(), None, "none", blob_params=BLOBS).process(
        color, depth, CAMERA, pose)

    [(detection, loc)] = result.accepted
    assert detection.label == DEPTH_BLOB_LABEL   # so manipulation can tell it from the model
    np.testing.assert_allclose(loc.position[:2], [1.1, 0.1], atol=0.03)


def test_depth_blob_fallback_ignores_an_empty_floor_and_a_too_tall_thing():
    pose = head_camera()
    pipeline = LitterPerception(NothingDetector(), None, "none", blob_params=BLOBS)
    color, depth = raw_frame(pose, [])
    assert not pipeline.process(color, depth, CAMERA, pose).accepted
    tall = can_at(1.1, 0.1, height=0.6)
    color, depth = raw_frame(pose, [tall])
    assert not pipeline.process(color, depth, CAMERA, pose).accepted


def test_model_detections_win_over_blobs():
    pose = head_camera()
    color, depth = raw_frame(pose, [can_at(1.1, 0.1)])
    result = LitterPerception(MaskDetector(), RecordingClassifier("can"), "none",
                              blob_params=BLOBS).process(color, depth, CAMERA, pose)
    assert [d.label for d, _ in result.accepted] == ["can"]


def test_depth_blobs_need_an_upright_camera():
    with pytest.raises(ValueError):
        LitterPerception(NothingDetector(), None, "cw90", blob_params=BLOBS)

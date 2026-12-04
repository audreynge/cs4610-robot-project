import os

import numpy as np

from clean_sweep_perception.snapshots import SnapshotSaver


def test_saves_about_once_per_period_and_keeps_the_newest(tmp_path):
    saver = SnapshotSaver(str(tmp_path), period=1.0, keep=3)
    image = np.zeros((8, 8, 3), np.uint8)
    saved = [saver.maybe_save(image, 100.0 + 0.4 * i) for i in range(15)]  # 0.4 s apart
    assert sum(p is not None for p in saved) == 5   # every third frame: 100.0, 101.2, ... 104.8
    assert sorted(os.listdir(tmp_path)) == ["102.4.jpg", "103.6.jpg", "104.8.jpg"]


def test_creates_the_folder(tmp_path):
    folder = tmp_path / "frames" / "head"
    SnapshotSaver(str(folder)).maybe_save(np.zeros((8, 8, 3), np.uint8), 5.0)
    assert os.listdir(folder) == ["5.0.jpg"]


def test_saves_depth_losslessly_in_millimeters_and_prunes_it_with_its_image(tmp_path):
    saver = SnapshotSaver(str(tmp_path), period=1.0, keep=1)
    image = np.zeros((4, 4, 3), np.uint8)
    depth = np.full((4, 4), 0.1234, np.float32)
    depth[0, 0] = 0.0                       # no data stays 0
    saver.maybe_save(image, 1.0, depth)
    import cv2
    mm = cv2.imread(str(tmp_path / "1.0.depth.png"), cv2.IMREAD_UNCHANGED)
    assert mm.dtype == np.uint16 and mm[1, 1] == 123 and mm[0, 0] == 0
    saver.maybe_save(image, 2.0, depth)     # keep=1: the older image and its depth go together
    assert sorted(os.listdir(tmp_path)) == ["2.0.depth.png", "2.0.jpg"]

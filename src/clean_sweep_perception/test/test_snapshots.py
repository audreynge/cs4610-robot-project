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

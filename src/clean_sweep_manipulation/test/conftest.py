"""Pin the robot settings the tests are written for, before config is imported.

config reads CLEAN_SWEEP_PLATFORM and CLEAN_SWEEP_DEX_WRIST from the environment, and the
robot's shell exports CLEAN_SWEEP_DEX_WRIST=1, which made a tray-drop test fail there only.
Tests that need the dex wrist patch config themselves (see test_pick_logic.py).
"""

import os

os.environ["CLEAN_SWEEP_PLATFORM"] = "real"
os.environ["CLEAN_SWEEP_DEX_WRIST"] = "0"

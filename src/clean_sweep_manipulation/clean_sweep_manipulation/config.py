"""Every tunable number for manipulation, in one place.

Values marked CALIBRATE are starting guesses: measure them with
`calibrate_gripper` and `demo_arm_gripper` in sim AND on the robot.

Two settings come from the environment so the same code runs everywhere:
    CLEAN_SWEEP_PLATFORM = real | sim     (gripper numbers differ between them)
    CLEAN_SWEEP_DEX_WRIST = 0 | 1         (Stretch 2 standard gripper = 0, the default;
                                           Stretch 3 / dex wrist = 1)
    CLEAN_SWEEP_AIM_FORWARD, CLEAN_SWEEP_AIM_OUT   (m, see AIM_FORWARD below)
    CLEAN_SWEEP_WRIST_CENTER_PASSES               (see WRIST_CENTER_PASSES below)
    CLEAN_SWEEP_TRAY_YAW, CLEAN_SWEEP_TRAY_PITCH, CLEAN_SWEEP_TRAY_LIFT  (see TRAY_DROP_YAW)
    CLEAN_SWEEP_GRASP_FORWARD, CLEAN_SWEEP_GRASP_OUT (m, see GRASP_FORWARD below)
"""

import math
import os

PLATFORM = os.environ.get("CLEAN_SWEEP_PLATFORM", "real")
HAS_DEX_WRIST = os.environ.get("CLEAN_SWEEP_DEX_WRIST", "0") == "1"

# How we grasp:
#   "side": standard Stretch gripper (Stretch 2). Fingers point straight out along the arm,
#           so lower to the object's height first, then extend the arm around it.
#   "top":  dex wrist pitched down. Extend over the object first, then lower onto it.
GRASP_MODE = "top" if HAS_DEX_WRIST else "side"

# ------------------------------------------------------------ ROS names
TRAJECTORY_ACTION = "/stretch_controller/follow_joint_trajectory"
JOINT_STATES_TOPIC = "/stretch/joint_states"
MODE_SERVICES = {
    "position": "/switch_to_position_mode",
    "navigation": "/switch_to_navigation_mode",
}
STOW_SERVICE = "/stow_the_robot"

# ---------------------------------------------------------- joint names
# The names the Stretch ROS 2 driver accepts (same in the MuJoCo sim driver).
LIFT = "joint_lift"
ARM = "wrist_extension"            # whole telescoping arm, meters
WRIST_YAW = "joint_wrist_yaw"
WRIST_PITCH = "joint_wrist_pitch"  # dex wrist only
WRIST_ROLL = "joint_wrist_roll"    # dex wrist only
GRIPPER_CMD = "gripper_aperture"   # command name used to open/close (meters on the real robot)
GRIPPER_FINGER = "joint_gripper_finger_left"  # name read back from joint states
HEAD_PAN = "joint_head_pan"
HEAD_TILT = "joint_head_tilt"
BASE_TRANSLATE = "translate_mobile_base"   # position mode only, relative (m)
BASE_ROTATE = "rotate_mobile_base"         # position mode only, relative (rad)

# Arm telescope joints in joint states (summed = extension), if wrist_extension is absent.
ARM_SEGMENTS = ["joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"]

LIFT_LIMITS = (0.0, 1.10)   # m
ARM_LIMITS = (0.0, 0.52)    # m

BASE_FRAME = "base_link"
GRASP_FRAME = "link_grasp_center"

# ---------------------------------------------------------------- poses
SAFE_LIFT = 0.60            # lift height to travel at, arm retracted (m)
if HAS_DEX_WRIST:
    WRIST_GRASP_POSE = {WRIST_YAW: 0.0, WRIST_PITCH: -math.pi / 2, WRIST_ROLL: 0.0}  # CALIBRATE sign
else:
    WRIST_GRASP_POSE = {WRIST_YAW: 0.0}   # gripper straight out along the arm, CALIBRATE

# ------------------------------------------------------------- grasping
# Where on the object the grasp center aims, measured up from the floor point
# object's floor point: this fraction of the object's height, but never below GRASP_MIN_HEIGHT.
# 0.5 grabbed bottles on the robot; 0.3 put the fingertips into the carpet. Tipping on closing
# is handled by re-centering just above the object (PRE_GRASP_CLEARANCE), not by grabbing low.
GRASP_HEIGHT_FRACTION = 0.5
GRASP_MIN_HEIGHT = 0.015    # m above the floor, CALIBRATE
PRE_GRASP_CLEARANCE = 0.05  # top grasp: stop this far above the object's top to re-center (m)
GRASP_Z_OFFSET = 0.0       # extra height on top of the above (m), CALIBRATE
PUT_DOWN_CLEARANCE = 0.01   # putting a maybe-held object back: stop the grasp center this far
                            # above where it closed, so the object lands rather than is pressed (m)
REACH_CORRECTION_MIN = 0.005  # arm out: correct the gripper if it's further than this off (m)
REACH_X_TOLERANCE = 0.03    # object may be this far ahead/behind the arm line (m)
MIN_SIDE_DISTANCE = 0.0     # object must be at least this far out from the retracted gripper (m)
# Fixed correction to where perception says the object is, in base_link (m), for picks that
# use perception. AIM_FORWARD > 0 aims further toward the robot's front, AIM_OUT > 0 further
# out along the arm. Measure a consistent miss on the robot and set it from the environment,
# e.g. CLEAN_SWEEP_AIM_FORWARD=0.03. Only needed while the close-up re-measure fails.
AIM_FORWARD = float(os.environ.get("CLEAN_SWEEP_AIM_FORWARD", "0"))
AIM_OUT = float(os.environ.get("CLEAN_SWEEP_AIM_OUT", "0"))
# When the base has to drive closer, park with the object this far out from the retracted
# gripper (m), i.e. this much arm extension. Mid-reach (0.26) put it about 0.38 m to the side,
# where the head looks so steeply down that the detector found nothing (2026-12-01, both
# robots); it detects reliably from 0.65 m+. Further out keeps the close-up re-measure working.
APPROACH_SIDE_DISTANCE = 0.40
# Wrist (gripper) camera, dex wrist only: run.sh runs a second litter_detector on it, publishing
# in base_link. Top grasps use it to center over the object before lowering, and after lifting
# to check the object isn't still on the floor. No messages on the topic -> both are skipped.
WRIST_DETECTIONS_TOPIC = "/wrist/litter/detections"
WRIST_SETTLE_S = 1.0          # after the arm stops, let it stop shaking before looking (s)
WRIST_WAIT_S = 3.0            # then wait this long for a detection from a fresh image (s)
WRIST_MATCH_RADIUS = 0.10     # a wrist detection this close to the aim point (xy, m) is the object
WRIST_CENTER_TOLERANCE = 0.005  # don't bother correcting smaller offsets (m). 1 cm let the
#                                 silicone tips slide off a can's curve (2026-12-04)
# Wrist-camera corrections per centering step: look, move, look again until within
# WRIST_CENTER_TOLERANCE (the idea behind Hello Robot's stretch_visual_servoing). 3 picked the
# can on the robot (2026-12-04) where 1 missed; CLEAN_SWEEP_WRIST_CENTER_PASSES=1 for the old way.
WRIST_CENTER_PASSES = max(1, int(os.environ.get("CLEAN_SWEEP_WRIST_CENTER_PASSES", "3")))
# Where the fingertips really meet, relative to where TF's link_grasp_center says (base_link,
# m): GRASP_FORWARD > 0 means the real grasp point is further toward the robot's front,
# GRASP_OUT > 0 further out along the arm. The wrist centering aims that point at the object,
# so a consistent off-center grasp (no calibrated URDF on 3134) is fixed here. Measure it by
# watching where the fingertips land on the can.
GRASP_FORWARD = float(os.environ.get("CLEAN_SWEEP_GRASP_FORWARD", "0"))
# 3134: the fingertips landed on the can's far edge; 0.015 centered them (2026-12-04).
GRASP_OUT = float(os.environ.get("CLEAN_SWEEP_GRASP_OUT", "0.015"))
WRIST_LEFT_BEHIND_MARGIN = 0.05  # seen no taller than the object + this: still on the floor (m)
# Depth blobs (anything raised off the floor, used when the model sees nothing up close) include
# reflections and the fingers on this floor: one next to a held can read as "still on the floor"
# (pick15, 2026-12-04). So the held check ignores them, and centering uses one only when no model
# detection matches and it is no wider than this ratio of the target's width.
# No lower bound: clear or shiny objects give partial depth. An empty clear bottle lying down (head
# width 0.101) gave only a 3.3 cm blob, its label; a 0.5 lower bound threw it out and the pick
# ended NOT_FOUND three times (2026-12-04 Snapple run). Flecks under ~1.5 cm are already dropped
# by the detector.
WRIST_BLOB_LABEL = "depth_blob"   # = clean_sweep_perception.pipeline.DEPTH_BLOB_LABEL
WRIST_BLOB_SIZE_RATIO = (0.0, 2.0)
GRASP_SETTLE_S = 0.5        # wait after closing/opening before checking (s)
LIFT_CONTACT_EFFORT = 60.0  # contact threshold when lowering (effort_pct). Must be above the
                            # lift's holding effort (37 measured on the Stretch 3), or it
                            # "detects contact" before moving.
CONTACT_RETRY_WAIT_S = 0.5  # after a contact stop, wait this long before retrying the next move
DEFAULT_RETRIES = 2         # extra grasp attempts after the first

# Gripper numbers differ between sim and the real robot. Fill them in from calibrate_gripper.
GRIPPER_BY_PLATFORM = {
    # Measured on the Stretch 3 (2026-11-18; finger and effort re-measured 2026-12-01). gripper_aperture is NOT a real width: the driver
    # maps it linearly onto the motor, and 0.09 only opens the fingers partway.
    "real": {
        "open": 0.30,                # gripper_aperture for open; the driver stops at its own limit
        "closed": -0.03,             # below 0 = keep squeezing
        "min_open": 0.03,
        "max_open": 0.15,
        "empty_closed_finger": -0.0840,  # finger reading when closed on nothing
        # Position check OFF: the fingertips flex, so the finger reads -0.080 whether it's
        # holding something (a book) or not. Only the squeeze effort differs.
        "holding_tolerance": None,
        "min_holding_effort": 26.1,  # |effort|: about 18-20 closed on nothing, 34 on an object
        # ...but a rigid can stops the fingers well short (-0.068 vs -0.084 empty, 2026-12-04)
        # with little effort (6): that far short counts as holding on its own.
        # Cans read -0.066 to -0.070 (0.014-0.018 short). But pick12 read -0.075 (0.009 short)
        # three times, holding the can once and empty twice (wrist frames, 2026-12-04), so that
        # band proves nothing: 0.007 would have called the empty gripper a success. Below this
        # gap the grasp is "unconfirmed", and a retry now puts a maybe-held object back down
        # before opening (it used to drop it, which is why this was once lowered to 0.007).
        "sure_holding_gap": 0.012,
    },
    "sim": {
        "open": 0.09,                # CALIBRATE (the sim passes this straight to MuJoCo)
        "closed": -0.03,             # CALIBRATE
        "min_open": 0.03,
        "max_open": 0.09,
        "empty_closed_finger": 0.0,  # CALIBRATE
        "holding_tolerance": 0.03,   # CALIBRATE
        "min_holding_effort": 0.0,   # sim effort may not be meaningful
    },
}
GRIPPER = GRIPPER_BY_PLATFORM[PLATFORM]

# -------------------------------------------------------------- dropping
# Hardcoded for the demo video: back away from the pick spot, then reach high and far.
BIN_DROP_BACKUP = 0.30      # drive this far backward before dropping (m); 0 = don't move
BIN_DROP_LIFT = 0.90        # lift height that clears the bin rim (m), CALIBRATE
BIN_DROP_ARM = 0.45         # arm extension that puts the gripper over the opening (m), CALIBRATE

# Drop into the tray mounted on the robot's base: arm fully in, wrist turned toward the mast
# (the fully retracted gripper is only just over the tray), then lowered until the object
# touches the tray so it isn't dropped from a height and doesn't bounce out.
TRAY_DROP_YAW = float(os.environ.get("CLEAN_SWEEP_TRAY_YAW", str(math.pi)))  # rad, CALIBRATE
# Pointing straight down, turning the wrist only spins the gripper in place (2026-12-04: the can
# went straight down outside the tray). Tilting it up from -pi/2 swings the fingertips toward
# the mast: about 6 cm at -1.0. Closer to 0 = further in (and closer to hitting the mast).
TRAY_DROP_PITCH = float(os.environ.get("CLEAN_SWEEP_TRAY_PITCH", "-1.0"))  # rad, CALIBRATE
# Lower to this lift height, then open: high enough that the gripper stays clear of the tray
# bottom (lowering to 0.30 "until contact" pressed the fingers into it, 2026-12-04; contact
# outside the tray was at 0.315), low enough that the can doesn't bounce out. Still stops early
# on contact, as a safety. Lower it a little at a time if the can drops from too high.
TRAY_DROP_LIFT = float(os.environ.get("CLEAN_SWEEP_TRAY_LIFT", "0.40"))  # m, CALIBRATE

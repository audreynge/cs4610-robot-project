"""Runs the pick and drop logic against a fake Stretch (no ROS).

The fake is a tiny kinematic model:
    grasp center (base_link) = (0, -(GRASP_Y0 + arm), lift - GRASP_Z_DROP)
When the gripper closes, it holds the object only if the grasp center is within
2 cm of the object's grasp point, so a wrong reach plan fails the test.
"""

import math
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clean_sweep_manipulation import config as C  # noqa: E402
from clean_sweep_manipulation import geometry as G  # noqa: E402
from clean_sweep_manipulation.stretch_control import RobotRunstopped, StretchControl  # noqa: E402

GRASP_Y0 = 0.25
GRASP_Z_DROP = 0.20
S45 = math.sin(math.pi / 4)


class FakeIO:
    def __init__(self, obj_base=None, slips=False, wrist_camera=False, false_hold=False,
                 soft=False, wheel_slip=0.0, arm_drift=0.0, arm_rise=0.0):
        self.j = {"joint_lift": 0.5, "wrist_extension": 0.0, "joint_gripper_finger_left": 0.0}
        self.eff = 0.0
        self.obj = obj_base          # (x, y, z) of the object's grasp point in base_link
        self.slips = slips
        self.wrist_camera = wrist_camera  # sees the object while it's on the floor
        self.false_hold = false_hold      # fingers read "holding" without the object
        self.soft = soft                  # held, but barely loads the fingers (paper)
        self.wheel_slip = wheel_slip      # base moves fall short by this fraction (carpet)
        self.arm_drift = arm_drift        # grasp center moves this much +x per m of extension
        self.arm_rise = arm_rise          # ... and this much +z per m of extension
        self.held = False
        self.calls = []              # ("move", pose, efforts) | ("mode", name)
        # map frame pose in base_link: robot at (1, 2) in map, facing +90 deg.
        self.map_tf = ((-2.0, 1.0, 0.0), (0.0, 0.0, -S45, S45))

    # --- io interface
    def joint_names(self):
        return list(self.j)

    def joint(self, name):
        return self.j[name], 0.0, (self.eff if name == "joint_gripper_finger_left" else 0.0)

    def grasp_center(self):
        ext = self.j["wrist_extension"]
        return (self.arm_drift * ext, -(GRASP_Y0 + ext),
                self.j["joint_lift"] - GRASP_Z_DROP + self.arm_rise * ext)

    def lookup(self, target, source):
        if source == "link_grasp_center":
            return self.grasp_center(), (0, 0, 0, 1)
        if source == "map":
            return self.map_tf
        return None

    def move(self, pose, efforts=None):
        self.calls.append(("move", dict(pose), efforts))
        for name, val in pose.items():
            if name == "gripper_aperture":
                if val < 0:   # closing
                    g = self.grasp_center()
                    near = self.held or (self.obj is not None and math.dist(g, self.obj) < 0.02)
                    self.held = near
                    near = near or self.false_hold
                    self.j["joint_gripper_finger_left"] = 0.12 if near else -0.05
                    self.eff = -20.0 if near and not self.soft else -1.0
                else:
                    self.held = False
                    self.j["joint_gripper_finger_left"] = val
                    self.eff = 0.0
            elif name == "translate_mobile_base":
                if self.obj is not None:
                    self.obj = tuple(G.point_after_base_translation(
                        self.obj, val * (1 - self.wheel_slip)))
            elif name == "rotate_mobile_base":
                if self.obj is not None:
                    self.obj = tuple(G.point_after_base_rotation(self.obj, val * (1 - self.wheel_slip)))
            else:
                self.j[name] = val
        if self.held and self.slips and pose.get("joint_lift") == C.SAFE_LIFT:
            self.held = False
            self.j["joint_gripper_finger_left"], self.eff = -0.05, -1.0
        return True

    def wrist_detections(self, timeout):
        if not self.wrist_camera:
            return None
        if self.obj is None:
            return []
        if self.held:   # up in the gripper, right under the camera: measures tall
            g = self.grasp_center()
            return [(g[0], g[1], g[2], g[2] + CAN_H / 2)]
        return [(self.obj[0], self.obj[1], self.obj[2], CAN_H)]

    def switch_mode(self, name):
        self.calls.append(("mode", name))
        return True

    def stow(self):
        return True

    def sleep(self, s):
        pass

    def log(self, level, msg):
        pass

    # --- helpers for asserts
    def moves(self, joint):
        return [c[1][joint] for c in self.calls if c[0] == "move" and joint in c[1]]


@pytest.fixture(autouse=True)
def calibrated(monkeypatch):
    monkeypatch.setitem(C.GRIPPER, "empty_closed_finger", -0.05)
    monkeypatch.setitem(C.GRIPPER, "holding_tolerance", 0.05)
    monkeypatch.setitem(C.GRIPPER, "min_holding_effort", 10.0)
    monkeypatch.setitem(C.GRIPPER, "sure_holding_gap", None)   # FakeIO's fingers stop far short


CAN_FLOOR = (0.0, -0.55, 0.0)   # can's center on the floor, beside the arm
CAN_W, CAN_H = 0.066, 0.12
CAN_GRASP_Z = C.GRASP_HEIGHT_FRACTION * CAN_H   # where the pick aims on the can
CAN_GRASP = (0.0, -0.55, CAN_GRASP_Z)


@pytest.mark.parametrize("mode", ["side", "top"])
def test_pick_succeeds_and_reaches_the_right_spot(mode):
    io = FakeIO(obj_base=CAN_GRASP)
    out = StretchControl(io, grasp_mode=mode).pick_object_at(CAN_FLOOR, CAN_W, CAN_H)
    assert out["result"] == StretchControl.SUCCESS, out
    assert out["attempts"] == 1
    assert io.j["wrist_extension"] == 0.0        # retracted (out of the camera's view)
    assert io.moves("gripper_aperture")[0] == pytest.approx(C.GRIPPER["open"])   # fully open
    assert not io.moves("rotate_mobile_base")    # navigation owns the approach


def test_side_grasp_lowers_before_extending_and_top_grasp_the_other_way():
    for mode, first in (("side", "lift"), ("top", "arm")):
        io = FakeIO(obj_base=CAN_GRASP)
        StretchControl(io, grasp_mode=mode).pick_object_at(CAN_FLOOR, CAN_W, CAN_H)
        seq = []
        for c in io.calls:
            if c[0] != "move":
                continue
            if c[2]:                                      # the contact-limited lift lowering
                seq.append("lift")
            elif c[1].get("wrist_extension", 0) > 0:     # reaching out
                seq.append("arm")
        assert seq[0] == first, (mode, seq)


def test_lowering_uses_a_contact_threshold():
    io = FakeIO(obj_base=CAN_GRASP)
    StretchControl(io, grasp_mode="side").pick_object_at(CAN_FLOOR, CAN_W, CAN_H)
    lowered = [c for c in io.calls if c[0] == "move" and c[2]]
    assert lowered and lowered[0][2] == {"joint_lift": C.LIFT_CONTACT_EFFORT}


def test_missed_grasp_retries_then_gives_up():
    io = FakeIO(obj_base=None)                   # nothing there to grab
    robot = StretchControl(io, grasp_mode="top")
    robot.wrist_sees_it_held = lambda *_: False
    out = robot.pick_object_at(CAN_FLOOR, 0.04, CAN_H, retries=2)
    assert out["result"] == StretchControl.GRASP_FAILED
    assert out["attempts"] == 3
    opens = [a for a in io.moves("gripper_aperture") if a > 0]
    assert opens and all(a == pytest.approx(C.GRIPPER["open"]) for a in opens)


def test_rechecks_after_the_gripper_backs_off():
    # Real gripper: stall protection drops the effort while lifting, though the object
    # is still held. The pick must squeeze again before the second check, not drop it.
    io = FakeIO(obj_base=CAN_GRASP)
    io_move = io.move

    def move(pose, efforts=None):
        ok = io_move(pose, efforts)
        if io.held and pose.get("joint_lift") == C.SAFE_LIFT:
            io.eff = -7.0                      # backed off, still holding
        return ok
    io.move = move
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out


def test_low_reading_before_the_lift_doesnt_drop_a_held_object():
    # Real gripper: the effort right after the first close can read like an empty gripper.
    io = FakeIO(obj_base=CAN_GRASP)
    io_move = io.move
    closes = []

    def move(pose, efforts=None):
        ok = io_move(pose, efforts)
        if pose.get("gripper_aperture", 0) < 0:
            closes.append(1)
            if len(closes) == 1:
                io.eff = -1.0                  # first squeeze reads low, still holding
        return ok
    io.move = move
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out


def test_slip_on_lift_counts_as_failure():
    io = FakeIO(obj_base=CAN_GRASP, slips=True)
    out = StretchControl(io, grasp_mode="side").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.GRASP_UNCERTAIN


def test_too_large_skips_without_moving():
    io = FakeIO()
    out = StretchControl(io).pick_object_at(CAN_FLOOR, object_width=C.GRIPPER["max_open"] + 0.01,
                                         object_height=0.2)
    assert out["result"] == StretchControl.TOO_LARGE
    assert not [c for c in io.calls if c[0] == "move"]


def test_lying_can_fits_a_top_grasp_but_not_a_side_grasp():
    # 23 oz Arizona can lying down: perception's width is its length, its height the diameter
    lying = dict(object_width=0.20, object_height=0.07, retries=0)
    assert StretchControl(FakeIO(), grasp_mode="side").pick_object_at(
        CAN_FLOOR, **lying)["result"] == StretchControl.TOO_LARGE
    assert StretchControl(FakeIO(), grasp_mode="top").pick_object_at(
        CAN_FLOOR, **lying)["result"] != StretchControl.TOO_LARGE


def test_not_beside_arm_asks_navigation_to_reposition():
    io = FakeIO()
    out = StretchControl(io).pick_object_at((0.20, -0.55, 0.0), CAN_W, CAN_H)
    assert out["result"] == StretchControl.NEEDS_REPOSITION
    assert out["reach"]["dx"] == pytest.approx(0.20)
    out = StretchControl(io).pick_object_at((0.0, 0.5, 0.0), CAN_W, CAN_H)
    assert out["result"] == StretchControl.NEEDS_REPOSITION


def litter_msg(x, y, z, frame="map", width=CAN_W, height=CAN_H):
    """Duck-typed clean_sweep_interfaces/LitterObject."""
    pos = types.SimpleNamespace(header=types.SimpleNamespace(frame_id=frame),
                                point=types.SimpleNamespace(x=x, y=y, z=z))
    return types.SimpleNamespace(position=pos, width=width, height=height)


def test_pick_litter_converts_from_map_frame():
    # Robot at (1, 2) in map facing +90 deg; this map point is (0, -0.55, z) in base_link.
    # Perception reports the can's center, half its height up.
    io = FakeIO(obj_base=CAN_GRASP)
    out = StretchControl(io, grasp_mode="side").pick_litter(litter_msg(1.55, 2.0, CAN_H / 2))
    assert out["result"] == StretchControl.SUCCESS, out


def test_pick_litter_applies_aim_correction(monkeypatch):
    monkeypatch.setattr(C, "AIM_FORWARD", 0.03)
    monkeypatch.setattr(C, "AIM_OUT", 0.02)
    robot = StretchControl(FakeIO(), grasp_mode="side")
    aimed = []
    robot.pick_object_at = lambda floor, **kw: aimed.append(floor)
    robot.pick_litter(litter_msg(0.10, -0.50, CAN_H / 2, frame="base_link"))
    assert aimed[0][0] == pytest.approx(0.13) and aimed[0][1] == pytest.approx(-0.52)


def test_pick_litter_without_tf_reports_error():
    io = FakeIO()
    out = StretchControl(io).pick_litter(litter_msg(1.0, 1.0, 0.0, frame="odom"))
    assert out["result"] == StretchControl.ERROR
    assert not [c for c in io.calls if c[0] == "move"]


def test_align_base_mode_turns_then_picks():
    # Object 0.5 m out on the right, 0.2 m ahead: within reach after one turn, no drive.
    io = FakeIO(obj_base=(0.2, -0.5, CAN_GRASP_Z))
    out = StretchControl(io, grasp_mode="side").pick_object_at(
        (0.2, -0.5, 0.0), CAN_W, CAN_H, align_base=True, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert len(io.moves("rotate_mobile_base")) == 1
    assert not io.moves("translate_mobile_base")


@pytest.mark.parametrize("floor_xy", [(0.8, 0.0), (0.3, -1.1), (-0.4, 0.9)])
def test_align_base_mode_drives_closer_when_out_of_reach(floor_xy):
    # Beyond 0.25 + 0.52 m after a turn alone: faces it, drives closer, turns, picks.
    io = FakeIO(obj_base=(*floor_xy, CAN_GRASP_Z))
    out = StretchControl(io, grasp_mode="side").pick_object_at(
        (*floor_xy, 0.0), CAN_W, CAN_H, align_base=True, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert io.moves("translate_mobile_base")[0] > 0


def test_drop_refuses_to_count_an_empty_gripper():
    io = FakeIO()
    assert StretchControl(io).drop_in_bin(backup=0) is False
    assert all(value < 0 for value in io.moves(C.GRIPPER_CMD))


def test_failed_pickup_lift_stops_with_gripper_closed():
    io = FakeIO(obj_base=CAN_GRASP)
    move = io.move

    def reject_carry_lift(pose, efforts=None):
        if io.held and pose.get(C.LIFT) == C.SAFE_LIFT:
            return False
        return move(pose, efforts)

    io.move = reject_carry_lift
    out = StretchControl(io, grasp_mode="side").pick_object_at(CAN_FLOOR, CAN_W, CAN_H)
    assert out["result"] == StretchControl.ERROR
    assert io.held
    assert io.moves(C.GRIPPER_CMD)[-1] == C.GRIPPER["closed"]
    assert io.j[C.ARM] == C.ARM_LIMITS[0]      # the arm still came in


def _driver_gripper_timeouts(io):
    """The real driver (picks 16, 18, 19 on 2026-12-04): a close that stops on an object, and
    an open to 0.30 (past the driver's limit), both end as error -4 timeouts, though the
    fingers did what they should."""
    move = io.move

    def timing_out(pose, efforts=None):
        ok = move(pose, efforts)
        if C.GRIPPER_CMD in pose and (pose[C.GRIPPER_CMD] > 0 or io.held):
            return False
        return ok
    io.move = timing_out


@pytest.mark.parametrize("mode", ["side", "top"])
def test_close_timing_out_on_the_object_still_picks_and_brings_it_in(mode):
    """Regression (robot): a close that timed out on the can returned ERROR and left the arm
    out at the floor holding it."""
    io = FakeIO(obj_base=CAN_GRASP)
    _driver_gripper_timeouts(io)
    out = StretchControl(io, grasp_mode=mode).pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert io.held
    # Carry pose: arm in, up high, wrist straight, still squeezing.
    assert io.j[C.ARM] == C.ARM_LIMITS[0]
    assert io.j[C.LIFT] == C.SAFE_LIFT
    assert io.j[C.WRIST_YAW] == C.WRIST_GRASP_POSE[C.WRIST_YAW]
    assert io.moves(C.GRIPPER_CMD)[-1] == C.GRIPPER["closed"]


def test_uncertain_grasp_also_ends_in_the_carry_pose():
    io = FakeIO(obj_base=CAN_GRASP, soft=True)
    _driver_gripper_timeouts(io)
    out = StretchControl(io, grasp_mode="side").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.GRASP_UNCERTAIN, out
    assert io.j[C.ARM] == C.ARM_LIMITS[0] and io.j[C.LIFT] == C.SAFE_LIFT


def test_carry_pose_leaves_the_arm_out_if_the_wrist_is_turned_in():
    io = FakeIO()
    io.j.update({C.ARM: 0.2, C.WRIST_YAW: 3.0})
    move = io.move

    def stuck_wrist(pose, efforts=None):
        if C.WRIST_YAW in pose:
            return False
        return move(pose, efforts)
    io.move = stuck_wrist
    assert StretchControl(io).carry_pose() is False
    assert io.j[C.ARM] == 0.2                  # retracting would hit the base
    assert io.j[C.LIFT] == C.SAFE_LIFT


def test_carry_pose_never_lowers_the_lift():
    io = FakeIO()
    io.j.update({C.LIFT: 0.9, C.ARM: 0.3})
    assert StretchControl(io).carry_pose() is True
    assert io.j[C.LIFT] == 0.9 and io.j[C.ARM] == 0.0


def test_drops_release_despite_gripper_timeouts():
    for drop in ("drop_in_tray", "drop_in_bin"):
        io = FakeIO()
        io.held = True
        _driver_gripper_timeouts(io)
        assert getattr(StretchControl(io), drop)() is True, drop
        assert not io.held


def test_drop_confirms_release_with_a_closed_gripper():
    io = FakeIO()
    io.held = True
    assert StretchControl(io).drop_in_bin() is True
    ap = io.moves("gripper_aperture")
    assert ap[0] < 0 and ap[1] > 0 and ap[-1] < 0              # opened over the bin, then closed to check
    assert io.j["wrist_extension"] == 0.0
    # Backs up first, then lifts, then reaches out.
    moves = [next(iter(c[1])) for c in io.calls if c[0] == "move"]
    assert moves[:3] == ["translate_mobile_base", "joint_lift", "wrist_extension"]
    assert io.calls[1][1]["translate_mobile_base"] == pytest.approx(-C.BIN_DROP_BACKUP)


def test_return_to_start_undoes_base_moves_in_reverse():
    io = FakeIO()
    io.held = True
    robot = StretchControl(io)
    robot.rotate_base(-0.08)
    robot.drive_base(0.02)
    robot.drop_in_bin()                          # backs up BIN_DROP_BACKUP
    io.calls.clear()
    assert robot.return_to_start() is True
    base = [c[1] for c in io.calls if c[0] == "move"
            and ("rotate_mobile_base" in c[1] or "translate_mobile_base" in c[1])]
    assert base == [{"translate_mobile_base": pytest.approx(C.BIN_DROP_BACKUP)},
                    {"translate_mobile_base": pytest.approx(-0.02)},
                    {"rotate_mobile_base": pytest.approx(0.08)}]
    assert io.j["wrist_extension"] == 0.0        # arm in before driving
    io.calls.clear()
    assert robot.return_to_start() is True and not io.calls   # nothing left to undo


def test_drop_detects_stuck_object():
    io = FakeIO(obj_base=None)
    robot = StretchControl(io)
    # Something still between the fingers when it closes to check:
    io.obj = io.grasp_center()
    real_move = io.move

    def move(pose, efforts=None):
        r = real_move(pose, efforts)
        io.obj = io.grasp_center()   # the object follows the gripper (stuck)
        return r
    io.move = move
    assert robot.drop_in_bin() is False


def test_wrist_camera_recenters_a_top_grasp():
    # The head camera's estimate is 4 cm off: the grasp misses without the wrist camera.
    actual = (CAN_GRASP[0] + 0.04, CAN_GRASP[1] - 0.03, CAN_GRASP[2])
    for wrist, expected in ((False, StretchControl.GRASP_UNCERTAIN), (True, StretchControl.SUCCESS)):
        io = FakeIO(obj_base=actual, wrist_camera=wrist)
        out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
        assert out["result"] == expected, (wrist, out)


def test_wrist_camera_catches_a_grasp_that_left_the_object_behind():
    # The finger effort says "holding", but the wrist camera still sees it on the floor.
    io = FakeIO(obj_base=(CAN_GRASP[0] + 0.04, *CAN_GRASP[1:]), wrist_camera=True, false_hold=True)
    robot = StretchControl(io, grasp_mode="top")
    robot.center_over_object = lambda obj: obj      # don't let it fix the aim
    out = robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.GRASP_UNCERTAIN, out
    # Without the camera, the same false reading counts as a success.
    io = FakeIO(obj_base=(CAN_GRASP[0] + 0.04, *CAN_GRASP[1:]), false_hold=True)
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS


def test_wrist_camera_confirms_a_soft_grasp_the_fingers_barely_feel():
    # Paper: held, but the squeeze effort looks like an empty gripper.
    io = FakeIO(obj_base=CAN_GRASP, wrist_camera=True, soft=True)
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    # Run through the retry path too. A light object can still be held despite low effort.
    io = FakeIO(obj_base=CAN_GRASP, soft=True)
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=2)
    assert io.held, out
    assert io.moves(C.ARM)[-1] == C.ARM_LIMITS[0]
    assert io.moves(C.GRIPPER_CMD)[-1] == C.GRIPPER["closed"]
    assert out["attempts"] == 1
    assert out["result"] == StretchControl.GRASP_UNCERTAIN


def test_approach_remeasures_after_wheel_slip():
    # Base moves fall 10% short. Lining up blind misses; re-measuring after each move
    # (what litter/refine does on the robot) gets it, and the grasp needs no base move.
    floor = (0.8, -0.3, 0.0)
    io = FakeIO(obj_base=(*floor[:2], CAN_GRASP_Z), wheel_slip=0.1)
    out = StretchControl(io, grasp_mode="top").pick_object_at(floor, CAN_W, CAN_H,
                                                              align_base=True, retries=0)
    assert out["result"] != StretchControl.SUCCESS

    io = FakeIO(obj_base=(*floor[:2], CAN_GRASP_Z), wheel_slip=0.1)
    robot = StretchControl(io, grasp_mode="top")
    point, settled = robot.approach(floor, measure=lambda: (io.obj[0], io.obj[1], 0.0))
    assert settled
    turns = len(io.moves("rotate_mobile_base"))
    out = robot.pick_object_at(point, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert len(io.moves("rotate_mobile_base")) == turns   # no blind re-alignment (only nudges)


def test_approach_without_a_measurement_says_not_settled():
    io = FakeIO(obj_base=(0.8, 0.0, CAN_GRASP_Z))
    _, settled = StretchControl(io).approach((0.8, 0.0, 0.0), measure=lambda: None)
    assert not settled


def test_top_grasp_corrects_for_the_arm_drifting_forward_as_it_extends():
    # Measured on the Stretch 3: 2.2 cm forward at 0.49 m of reach, more than the 2 cm the
    # fake gripper tolerates. The pick re-reads the grasp center after extending and nudges.
    io = FakeIO(obj_base=CAN_GRASP, arm_drift=0.08, arm_rise=0.08)   # 2.4 cm each at 0.3 m
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert io.moves("translate_mobile_base")       # nudged along x


def test_top_grasp_stops_above_the_object_to_recenter_before_going_down_around_it():
    io = FakeIO(obj_base=(CAN_GRASP[0] + 0.03, *CAN_GRASP[1:]), wrist_camera=True)
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    lowered = [c[1]["joint_lift"] - GRASP_Z_DROP for c in io.calls if c[0] == "move" and c[2]]
    assert lowered == pytest.approx([CAN_H + C.PRE_GRASP_CLEARANCE, CAN_GRASP_Z])


def test_runstop_stops_the_pick_instead_of_retrying():
    io = FakeIO(obj_base=CAN_GRASP)

    def move(pose, efforts=None):
        raise RobotRunstopped("runstopped")
    io.move = move
    with pytest.raises(RobotRunstopped):
        StretchControl(io).pick_object_at(CAN_FLOOR, CAN_W, CAN_H)


def _centering_error(passes):
    """Arm out over a can that's 4 cm ahead of the aim; base moves fall half short (carpet)."""
    io = FakeIO(wrist_camera=True, wheel_slip=0.5)
    robot = StretchControl(io, grasp_mode="top")
    io.j["wrist_extension"] = 0.3
    aim = io.grasp_center()
    io.obj = (aim[0] + 0.04, aim[1], aim[2])
    robot.center_over_object(aim, passes=passes)
    return abs(io.obj[0] - io.grasp_center()[0])


def test_wrist_centering_once_leaves_the_slip_error():
    assert _centering_error(passes=1) == pytest.approx(0.02, abs=0.002)


def test_wrist_centering_repeats_until_within_tolerance():
    assert _centering_error(passes=4) < C.WRIST_CENTER_TOLERANCE + 1e-9


def test_wrist_centering_defaults_to_three_passes():
    assert C.WRIST_CENTER_PASSES == 3


def test_grasp_offset_shifts_where_the_wrist_centering_puts_the_gripper(monkeypatch):
    monkeypatch.setattr(C, "GRASP_OUT", 0.01)
    io = FakeIO(wrist_camera=True)
    robot = StretchControl(io, grasp_mode="top")
    io.j["wrist_extension"] = 0.3
    aim = io.grasp_center()
    io.obj = aim
    robot.center_over_object(aim, passes=3)
    # The real tips are 1 cm further out than TF's grasp center, so TF's center stops 1 cm
    # further in (y is negative outward) and the tips land on the object.
    assert io.grasp_center()[1] - io.obj[1] == pytest.approx(0.01, abs=0.001)


def test_tray_drop_goes_in_turns_high_then_lowers_with_contact_and_opens():
    io = FakeIO()
    io.held = True
    io.j["wrist_extension"] = 0.1
    assert StretchControl(io).drop_in_tray(yaw=3.0, lift=0.3) is True
    seq = [(next(iter(c[1])), c[1][next(iter(c[1]))], c[2]) for c in io.calls if c[0] == "move"]
    names = [n for n, _, _ in seq]
    assert names[:6] == ["wrist_extension", "joint_lift", C.GRIPPER_CMD, C.WRIST_YAW,
                         C.GRIPPER_CMD, "joint_lift"]
    assert seq[0][1] == 0.0                              # arm fully in first
    assert seq[1][1] == C.SAFE_LIFT                      # up high before turning the wrist
    assert seq[2][1] < 0 and seq[4][1] < 0               # squeezed again before and after turning
    assert seq[3][1] == 3.0
    assert seq[5][1] == 0.3 and seq[5][2]                # then lowered, stopping on contact
    assert names[6] == C.GRIPPER_CMD and seq[6][1] > 0   # opened down at the tray
    assert io.j["joint_lift"] == C.SAFE_LIFT and io.moves(C.GRIPPER_CMD)[-1] < 0


def test_tray_drop_reports_an_object_that_did_not_fall_out():
    io = FakeIO()
    robot = StretchControl(io)
    real_move = io.move

    def move(pose, efforts=None):
        r = real_move(pose, efforts)
        io.obj = io.grasp_center()   # stuck to the gripper
        return r
    io.move = move
    assert robot.drop_in_tray() is False


def test_travel_pose_straightens_a_turned_in_wrist_before_retracting():
    """Regression (robot): a wrist left turned in over the tray hit the base on retract."""
    io = FakeIO()
    io.j.update({"joint_lift": 0.3, "wrist_extension": 0.1, C.WRIST_YAW: 3.0})
    assert StretchControl(io).travel_pose()
    names = [next(iter(c[1])) for c in io.calls if c[0] == "move"]
    assert names.index("joint_lift") < names.index(C.WRIST_YAW) < names.index("wrist_extension")


def test_tray_drop_straightens_the_wrist_even_when_opening_fails():
    io = FakeIO()
    io.held = True
    move = io.move

    def refuse_open(pose, efforts=None):
        if pose.get(C.GRIPPER_CMD, -1) > 0:
            return False
        return move(pose, efforts)
    io.move = refuse_open
    assert StretchControl(io).drop_in_tray(yaw=3.0) is False
    assert io.j[C.WRIST_YAW] == C.WRIST_GRASP_POSE[C.WRIST_YAW]
    assert io.j["joint_lift"] == C.SAFE_LIFT


def test_top_grasp_opens_only_once_the_arm_is_out():
    """A retry may start with the object still in the gripper: drop it back where it was."""
    io = FakeIO(obj_base=CAN_GRASP)
    StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    names = [(next(iter(c[1])), c[1][next(iter(c[1]))]) for c in io.calls if c[0] == "move"]
    first_open = next(i for i, (n, v) in enumerate(names) if n == C.GRIPPER_CMD and v > 0)
    first_out = next(i for i, (n, v) in enumerate(names) if n == C.ARM and v > 0)
    assert first_out < first_open


def test_tray_drop_tilts_a_dex_wrist_in_before_lowering(monkeypatch):
    monkeypatch.setattr(C, "HAS_DEX_WRIST", True)
    monkeypatch.setattr(C, "WRIST_GRASP_POSE",
                        {C.WRIST_YAW: 0.0, C.WRIST_PITCH: -math.pi / 2, C.WRIST_ROLL: 0.0})
    io = FakeIO()
    io.held = True
    assert StretchControl(io).drop_in_tray(yaw=3.0, pitch=-1.0, lift=0.3) is True
    names = [next(iter(c[1])) for c in io.calls if c[0] == "move"]
    yaw_at, pitch_at = names.index(C.WRIST_YAW), names.index(C.WRIST_PITCH)
    lower_at = next(i for i, c in enumerate([c for c in io.calls if c[0] == "move"])
                    if c[1].get("joint_lift") == 0.3)
    assert yaw_at < pitch_at < lower_at
    assert io.moves(C.WRIST_PITCH)[0] == -1.0
    assert io.j[C.WRIST_PITCH] == -math.pi / 2     # pointing down again afterward


def _pick15_fingers(io):
    """Pick15's readings (2026-12-04): closed on a can the finger stopped at -0.070 with effort
    -7.9; closed on nothing it reads -0.084. Too little effort for the effort check alone."""
    move = io.move

    def move_with_real_fingers(pose, efforts=None):
        ok = move(pose, efforts)
        if pose.get(C.GRIPPER_CMD, 0) < 0:
            io.j["joint_gripper_finger_left"], io.eff = (-0.070, -7.9) if io.held else (-0.084, -19.9)
        return ok
    io.move = move_with_real_fingers


REAL_SURE_GAP = C.GRIPPER_BY_PLATFORM["real"]["sure_holding_gap"]


@pytest.fixture
def real_finger_numbers(monkeypatch):
    monkeypatch.setitem(C.GRIPPER, "empty_closed_finger", -0.084)
    monkeypatch.setitem(C.GRIPPER, "holding_tolerance", None)
    monkeypatch.setitem(C.GRIPPER, "min_holding_effort", 26.1)
    monkeypatch.setitem(C.GRIPPER, "sure_holding_gap", REAL_SURE_GAP)   # what the robot runs


def test_fingers_on_a_can_beat_a_wrist_camera_that_says_it_is_on_the_floor(real_finger_numbers):
    """Regression (pick15): the can was in the gripper, a junk wrist detection said "still on
    the floor", the retry let go of it. Fingers stopped well short of closed win."""
    io = FakeIO(obj_base=CAN_GRASP)
    _pick15_fingers(io)
    robot = StretchControl(io, grasp_mode="top")
    robot.wrist_sees_it_held = lambda *_: False
    out = robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=2)
    assert out["result"] == StretchControl.SUCCESS, out
    assert out["attempts"] == 1
    assert io.held and robot.may_hold


def test_wrist_camera_still_vetoes_an_ambiguous_finger_reading(real_finger_numbers):
    # Fingers closed all the way (nothing rigid) but squeezing hard: only the effort says
    # "holding". The camera seeing it on the floor makes that unconfirmed, not a success.
    io = FakeIO(obj_base=None)
    move = io.move

    def closed_but_squeezing(pose, efforts=None):
        ok = move(pose, efforts)
        if pose.get(C.GRIPPER_CMD, 0) < 0:
            io.j["joint_gripper_finger_left"], io.eff = -0.083, -30.0
        return ok
    io.move = closed_but_squeezing
    robot = StretchControl(io, grasp_mode="top")
    robot.wrist_sees_it_held = lambda *_: False
    out = robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.GRASP_UNCERTAIN, out


def _lift_at_first_open(io, after=0):
    """Lift height when the gripper first opened, among io.calls[after:]."""
    lift = None
    for c in io.calls[after:]:
        if c[0] != "move":
            continue
        if c[1].get(C.GRIPPER_CMD, -1) > 0:
            return lift
        if C.LIFT in c[1]:
            lift = c[1][C.LIFT]
    return None


@pytest.mark.parametrize("mode", ["top", "side"])
def test_retry_after_an_unconfirmed_grasp_puts_the_object_down_before_opening(mode):
    """Regression (pick15): the retry opened at the carry height and dropped the can ~45 cm."""
    io = FakeIO(obj_base=CAN_GRASP, soft=True)        # held, but the fingers can't tell
    robot = StretchControl(io, grasp_mode=mode)
    first = robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert first["result"] == StretchControl.GRASP_UNCERTAIN and io.held and robot.may_hold

    mark = len(io.calls)
    robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)    # demo_pick's retry
    open_lift = _lift_at_first_open(io, mark)
    put_down = [c for c in io.calls[mark:] if c[0] == "move" and c[2]][0][1][C.LIFT]
    assert open_lift == put_down                      # opened down at the floor, not up high
    assert put_down - GRASP_Z_DROP == pytest.approx(CAN_GRASP_Z + C.PUT_DOWN_CLEARANCE)


def test_a_first_pick_opens_up_high_without_putting_anything_down():
    io = FakeIO(obj_base=CAN_GRASP)
    robot = StretchControl(io, grasp_mode="top")
    assert not robot.may_hold
    robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert _lift_at_first_open(io) == C.SAFE_LIFT


def test_a_confirmed_release_clears_may_hold():
    for drop in ("drop_in_tray", "drop_in_bin"):
        io = FakeIO()
        io.held = True
        robot = StretchControl(io)
        robot.may_hold = True
        assert getattr(robot, drop)() is True
        assert not robot.may_hold, drop


# ---- Phase 2: wrist depth blobs (x, y, z, height, width, is_blob) --------------------------

def _wrist_robot(seen):
    io = FakeIO()
    io.j["wrist_extension"] = 0.3
    io.wrist_detections = lambda timeout: list(seen(io) if callable(seen) else seen)
    return io, StretchControl(io, grasp_mode="top")


def test_held_check_ignores_a_depth_blob_beside_the_can():
    """Regression (pick15): a 6 cm blob next to the held can read as "still on the floor"."""
    aim = (0.0, -0.55, CAN_GRASP_Z)
    blob = (0.02, -0.56, 0.03, 0.06, 0.06, True)
    _, robot = _wrist_robot([blob])
    assert robot.wrist_sees_it_held(aim, CAN_H) is None          # can't tell: fingers decide
    model = (0.02, -0.56, 0.03, 0.06, 0.06, False)
    _, robot = _wrist_robot([model])
    assert robot.wrist_sees_it_held(aim, CAN_H) is False         # the model still can say so


def test_centering_prefers_a_model_detection_over_a_nearer_blob():
    def seen(io):
        g = io.grasp_center()
        return [(g[0] + 0.01, g[1], g[2], 0.06, 0.06, True),     # blob 1 cm off
                (g[0] + 0.04, g[1], g[2], 0.12, 0.066, False)]   # model 4 cm off
    io, robot = _wrist_robot(seen)
    robot._target_width = CAN_W
    start = io.grasp_center()
    robot._center_once(start)
    assert robot.last_pick["wrist_source"] == "model"
    assert io.moves("translate_mobile_base")[-1] == pytest.approx(0.04, abs=0.002)


def test_centering_uses_a_right_sized_blob_but_not_a_floor_sized_one():
    for width, used in ((0.06, True), (0.30, False)):
        def seen(io, width=width):
            g = io.grasp_center()
            return [(g[0] + 0.03, g[1], g[2], 0.10, width, True)]
        io, robot = _wrist_robot(seen)
        robot._target_width = CAN_W
        _, moved = robot._center_once(io.grasp_center())
        assert moved is used, width
        assert robot.last_pick["wrist_source"] == ("depth blob" if used else None)



def test_centering_uses_a_partial_blob_of_a_clear_bottle():
    """Snapple run (2026-12-04): the head saw a bottle 0.101 wide; up close the wrist got only the
    label as depth, a 3.3 cm blob 4.2 cm from the aim. It was thrown out as too small and the pick
    ended NOT_FOUND. It must be used."""
    def seen(io):
        g = io.grasp_center()
        return [(g[0] + 0.042, g[1], g[2], 0.03, 0.033, True)]
    io, robot = _wrist_robot(seen)
    robot._target_width = 0.101
    _, moved = robot._center_once(io.grasp_center())
    assert moved and robot.last_pick["wrist_source"] == "depth blob"

def test_pick12_reading_is_not_proof_of_holding(real_finger_numbers):
    """pick12 read -0.075 three times: holding the can once, empty twice (wrist frames). It must
    not count as a sure hold, or an empty gripper is a success. Cans read -0.066 to -0.070."""
    robot = StretchControl(FakeIO())
    for finger, sure in ((-0.075, False), (-0.070, True), (-0.066, True), (-0.084, False)):
        robot.io.j["joint_gripper_finger_left"] = finger
        assert robot.fingers_blocked() is sure, finger


# ---- Phase 3: don't close where the wrist camera found nothing -----------------------------

def test_wrist_camera_seeing_nothing_under_the_gripper_means_no_grab():
    """pick15 attempts 2-3, pick12 attempt 2: the can was gone; the robot closed on floor."""
    io = FakeIO(obj_base=None, wrist_camera=True)      # camera running, nothing there
    robot = StretchControl(io, grasp_mode="top")
    out = robot.pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=2)
    assert out["result"] == StretchControl.NOT_FOUND, out
    assert out["attempts"] == 1                        # the caller re-measures; no blind retries
    lowered = [c[1][C.LIFT] - GRASP_Z_DROP for c in io.calls if c[0] == "move" and c[2]]
    assert lowered == pytest.approx([CAN_H + C.PRE_GRASP_CLEARANCE])   # never went down to grab
    assert io.j[C.ARM] == C.ARM_LIMITS[0] and io.j[C.LIFT] == C.SAFE_LIFT   # backed off
    assert not robot.may_hold


def test_found_only_on_the_close_up_look_still_grabs():
    """pick24: nothing matched from high up, the close-up look found the can, and it was held."""
    io = FakeIO(obj_base=CAN_GRASP, wrist_camera=True)
    real = io.wrist_detections
    looks = []

    def only_close_up(timeout):
        looks.append(io.j[C.LIFT])
        return [] if io.j[C.LIFT] >= C.SAFE_LIFT else real(timeout)
    io.wrist_detections = only_close_up
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out
    assert any(lift >= C.SAFE_LIFT for lift in looks)  # it did look from high up first


def test_without_the_wrist_camera_it_still_grabs_at_the_estimate():
    io = FakeIO(obj_base=CAN_GRASP, wrist_camera=False)   # no images at all: can't tell
    out = StretchControl(io, grasp_mode="top").pick_object_at(CAN_FLOOR, CAN_W, CAN_H, retries=0)
    assert out["result"] == StretchControl.SUCCESS, out

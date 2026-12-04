"""The pick-drop-reset loop (cycles.run_cycles) and the reset between objects, no ROS.

The two-object tests run the real pick and tray drop against test_pick_logic's FakeIO; the
rest use a stub robot that returns scripted pick results.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from clean_sweep_manipulation import config as C  # noqa: E402
from clean_sweep_manipulation.cycles import FAILED, PICKED, NoMoreLitter, run_cycles  # noqa: E402
from clean_sweep_manipulation.stretch_control import StretchControl  # noqa: E402
from test_pick_logic import CAN_H, CAN_W, FakeIO, calibrated  # noqa: E402,F401

SPOTS = [(0.0, -0.55, 0.0), (0.0, -0.62, 0.0)]   # two cans' floor points, beside the arm


def _finder(targets):
    left = list(targets)

    def find():
        if not left:
            raise NoMoreLitter("nothing confirmed")
        return left.pop(0)
    return find


def _real_loop(targets, present, **kw):
    """Real StretchControl on FakeIO, top grasp with the wrist camera as on the robot.
    present[i]: is target i really there to grab?"""
    io = FakeIO(wrist_camera=True)
    robot = StretchControl(io, grasp_mode="top")
    marks, finds = [], []
    next_target = _finder(range(len(targets)))

    def find():
        finds.append(next_target())
        return finds[-1]

    def pick(i):
        floor = targets[i]
        io.obj = (floor[0], floor[1], floor[2] + C.GRASP_HEIGHT_FRACTION * CAN_H) if present[i] else None
        return robot.pick_object_at(floor, CAN_W, CAN_H, retries=0)

    results, why, ok = run_cycles(robot, find, pick, lambda t, s: marks.append((t, s)),
                                  say=lambda *a: None, **kw)
    return io, robot, results, why, ok, marks, finds


def test_picks_two_objects_drops_both_in_the_tray_then_stops_when_none_are_left():
    io, robot, results, why, ok, marks, _ = _real_loop(SPOTS, [True, True], count=5, auto_tray=True)
    assert [r["result"] for r in results] == [StretchControl.SUCCESS] * 2
    assert marks == [(0, PICKED), (1, PICKED)]
    assert ok and why.startswith("no more litter")
    opens_at_tray = [c for c in io.calls if c[0] == "move" and C.WRIST_YAW in c[1]
                     and c[1][C.WRIST_YAW] == C.TRAY_DROP_YAW]
    assert len(opens_at_tray) == 2                       # one tray drop per object
    assert not io.held and not robot.may_hold
    # Ends in the starting pose: arm in, high, wrist straight.
    assert io.j["wrist_extension"] == C.ARM_LIMITS[0] and io.j["joint_lift"] == C.SAFE_LIFT
    assert abs(io.j.get(C.WRIST_YAW, 0.0)) < 0.15


def test_a_missed_object_is_marked_failed_and_the_loop_moves_on():
    _, _, results, why, ok, marks, _ = _real_loop(SPOTS, [False, True], count=5, auto_tray=True)
    assert results[0]["result"] == StretchControl.NOT_FOUND
    assert results[1]["result"] == StretchControl.SUCCESS
    assert marks == [(0, FAILED), (1, PICKED)]           # FAILED: the next scan skips it
    assert ok


def test_count_limits_the_number_of_objects():
    _, _, results, why, ok, marks, finds = _real_loop(SPOTS, [True, True], count=1, auto_tray=True)
    assert finds == [0] and len(results) == 1 and ok and why == "done"


# ---- stub robot: scripted pick results ------------------------------------------------------

class StubRobot:
    SUCCESS, GRASP_FAILED, GRASP_UNCERTAIN = "SUCCESS", "GRASP_FAILED", "GRASP_UNCERTAIN"
    NEEDS_REPOSITION, TOO_LARGE, ERROR, NOT_FOUND = "NEEDS_REPOSITION", "TOO_LARGE", "ERROR", "NOT_FOUND"

    def __init__(self, drop_ok=True, reset_ok=True):
        self.drop_ok, self.reset_ok = drop_ok, reset_ok
        self.calls = []

    def drop_in_tray(self):
        self.calls.append("drop")
        return self.drop_ok

    def return_to_start(self):
        self.calls.append("return")
        return True

    def reset_for_next_pick(self):
        self.calls.append("reset")
        return self.reset_ok


def _stub_loop(codes, robot=None, answers=(), **kw):
    robot = robot or StubRobot()
    asked, marks = [], []
    answers = list(answers)
    codes = list(codes)

    def ask(q):
        asked.append(q)
        return answers.pop(0)

    def pick(t):
        return {"result": codes.pop(0), "attempts": 1, "message": "m"}

    out = run_cycles(robot, _finder(range(len(codes))), pick,
                     lambda t, s: marks.append((t, s)), ask=ask, say=lambda *a: None, **kw)
    return robot, out, asked, marks


def test_a_drop_that_leaves_the_object_in_the_gripper_stops_the_loop():
    robot, (results, why, ok), _, marks = _stub_loop(["SUCCESS", "SUCCESS"],
                                                     StubRobot(drop_ok=False), count=2, auto_tray=True)
    assert not ok and "still in the gripper" in why
    assert len(results) == 1 and robot.calls == ["drop"]   # never reached for the second
    assert marks == [(0, PICKED)]


def test_a_failed_reset_stops_before_the_next_object():
    robot, (results, why, ok), _, _ = _stub_loop(["SUCCESS", "SUCCESS"],
                                                 StubRobot(reset_ok=False), count=2, auto_tray=True)
    assert not ok and len(results) == 1 and robot.calls == ["drop", "return", "reset"]


def test_an_error_stops_the_loop():
    robot, (results, why, ok), _, marks = _stub_loop(["ERROR", "SUCCESS"], count=2, auto_tray=True)
    assert not ok and len(results) == 1 and robot.calls == [] and marks == []


def test_an_unconfirmed_grasp_is_asked_about_even_with_auto_tray():
    robot, (results, why, ok), asked, marks = _stub_loop(["GRASP_UNCERTAIN", "SUCCESS"],
                                                         answers=["y"], count=2, auto_tray=True)
    assert len(asked) == 1 and "not confirmed" in asked[0]
    assert ok and robot.calls == ["drop", "return", "reset", "drop", "return"]
    assert marks == [(0, PICKED), (1, PICKED)]


def test_an_unconfirmed_grasp_declined_stops_with_the_gripper_closed_in_place():
    robot, (results, why, ok), _, _ = _stub_loop(["GRASP_UNCERTAIN"], answers=["n"], count=3)
    assert not ok and robot.calls == []                  # no drop, no driving back


def test_single_pick_still_asks_before_the_tray_and_returns_to_start():
    """count=1 without auto_tray is the old demo_pick: ask, drop, drive back."""
    robot, (_, why, ok), asked, _ = _stub_loop(["SUCCESS"], answers=["y"])
    assert asked == ["Drop it in the tray? [y/N] "] and robot.calls == ["drop", "return"]
    assert ok and why == "done"
    robot, (_, why, ok), _, marks = _stub_loop(["SUCCESS"], answers=[""])
    assert robot.calls == ["return"] and ok and "kept" in why and marks == [(0, PICKED)]


# ---- StretchControl.reset_for_next_pick ----------------------------------------------------

def test_reset_forgets_the_last_pick_and_returns_to_the_starting_pose():
    io = FakeIO()
    io.j.update({"joint_lift": 0.3, "wrist_extension": 0.3, C.WRIST_YAW: 3.0})
    robot = StretchControl(io)
    robot.last_pick = {"wrist_source": "model"}
    robot._target_width, robot._wrist_looked, robot._wrist_found = 0.1, True, True
    assert robot.reset_for_next_pick()
    assert robot.last_pick == {} and robot._target_width is None
    assert not robot._wrist_looked and not robot._wrist_found
    assert io.j["wrist_extension"] == C.ARM_LIMITS[0] and io.j["joint_lift"] == C.SAFE_LIFT
    assert abs(io.j[C.WRIST_YAW]) < 0.15


def test_reset_refuses_while_the_gripper_may_still_hold_something():
    io = FakeIO()
    robot = StretchControl(io)
    robot.may_hold = True
    assert robot.reset_for_next_pick() is False
    assert not [c for c in io.calls if c[0] == "move"]   # didn't move, didn't open

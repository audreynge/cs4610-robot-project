"""Pick one object, then (optionally) test the bin drop.

Target from perception: sweeps the head across the floor with litter/scan (repeating for up
to detect_timeout s until something is CONFIRMED) and picks the nearest. Without that service
(the ground-truth stub in sim) it points the head at the arm side (-p head_pan:=,
-p head_tilt:= in rad) and polls litter/detect instead. With align_base it first
drives up to it, re-measuring with litter/refine after every base move (wheels slip), then
grasps with the arm alone. It does that again before each retry (-p attempts:=, default 3),
since a miss can push the object.

    ros2 run clean_sweep_manipulation demo_pick --ros-args -p source:=perception

Target typed in: object center ON THE FLOOR, in `frame` (default base_link), plus its size.

    ros2 run clean_sweep_manipulation demo_pick --ros-args \
        -p x:=0.0 -p y:=-0.55 -p z:=0.0 -p width:=0.066 -p height:=0.12

Every perception pick appends a line to robot_logs/picks.jsonl (-p pick_log:=, -p note:="hit").

align_base defaults to true here (manipulation turns/drives the base itself);
pass -p align_base:=false once navigation does the final approach.
At the end it undoes its own base moves (alignment turn, bin-drop back-up) so it ends
where it started; pass -p return_to_start:=false to stay put.
"""

import json
import math
import time

from clean_sweep_manipulation import config as C
from clean_sweep_manipulation.robot_io import _wait, make_robot
from clean_sweep_manipulation.stretch_control import RobotRunstopped


def _param(node, name, default):
    p = node.get_parameter_or(name, None)
    return default if p is None or p.value is None else p.value


def _record_pick(path, robot, litter, far, refined, out, note):
    """One JSON line per pick: the estimate, where the gripper closed, and how it went.

    Compare the aim and gripper positions across picks to see a consistent miss (then set
    CLEAN_SWEEP_AIM_FORWARD / _OUT). `-p note:=...` adds your own verdict, e.g. "hit".
    """
    line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": litter.label,
            "width": litter.width, "height": litter.height, "far_base": far, "refined": refined,
            "result": out["result"], "attempts": out["attempts"], "message": out["message"],
            "note": note, **robot.last_pick}
    with open(path, "a") as f:
        f.write(json.dumps(line, default=float) + "\n")


def _nearest_by_base_distance(robot, objs):
    def dist(o):
        p = robot.to_base_frame((o.position.point.x, o.position.point.y, o.position.point.z),
                                o.position.header.frame_id)
        return math.hypot(p[0], p[1])

    return min(objs, key=dist)


def _scan_for_litter(robot, scan, timeout_s):
    """Sweep the head with litter/scan, repeating until something is CONFIRMED."""
    from clean_sweep_interfaces.msg import LitterObject
    from clean_sweep_interfaces.srv import ScanForLitter

    deadline = time.monotonic() + timeout_s
    while True:
        print("sweeping the head to look for litter...")
        res = _wait(scan.call_async(ScanForLitter.Request(fresh_only=True)), 120.0)
        if res is None or not res.success:
            raise RuntimeError(f"litter scan failed: {res.message if res else 'timed out'}")
        objs = [o for o in res.objects if o.state == LitterObject.STATE_CONFIRMED]
        if objs:
            return _nearest_by_base_distance(robot, objs)
        if time.monotonic() > deadline:
            raise RuntimeError(f"no CONFIRMED litter after {timeout_s:.0f} s of scanning")


def _find_litter(robot, node, timeout_s):
    """Nearest CONFIRMED litter: head sweep if litter/scan exists, else fixed look + poll."""
    from clean_sweep_interfaces.srv import ScanForLitter

    scan = node.create_client(ScanForLitter, "litter/scan")
    if scan.wait_for_service(timeout_sec=5.0):
        return _scan_for_litter(robot, scan, timeout_s)
    print("litter/scan not available (sim stub?): looking at the arm side instead")
    # Look down at the floor on the arm side (pan negative = right, tilt negative = down).
    robot.set_head(pan=float(_param(node, "head_pan", -math.pi / 2)),
                   tilt=float(_param(node, "head_tilt", -1.0)))
    return _nearest_confirmed(robot, timeout_s)


def _nearest_confirmed(robot, timeout_s=60.0):
    """Poll litter/detect until something is CONFIRMED (the registry needs a few frames)."""
    from clean_sweep_interfaces.msg import LitterObject
    from clean_sweep_interfaces.srv import DetectLitter

    client = robot.node.create_client(DetectLitter, "litter/detect")
    if not client.wait_for_service(timeout_sec=30.0):
        raise RuntimeError("litter/detect not available: start perception or ground_truth_stub")
    deadline = time.monotonic() + timeout_s
    seen = None
    while True:
        res = _wait(client.call_async(DetectLitter.Request()), 10.0)
        found = list(res.objects) if res else []
        objs = [o for o in found if o.state == LitterObject.STATE_CONFIRMED]
        if objs:
            break
        if len(found) != seen:
            seen = len(found)
            print(f"waiting for a CONFIRMED object ({seen} tracked, none confirmed yet)...")
        if time.monotonic() > deadline:
            raise RuntimeError(f"no CONFIRMED litter after {timeout_s:.0f} s "
                               f"({len(found)} tracked). Is it in the camera's view?")
        time.sleep(1.0)

    return _nearest_by_base_distance(robot, objs)


def _base_point(robot, litter):
    p = litter.position.point
    return robot.to_base_frame((p.x, p.y, p.z), litter.position.header.frame_id)


def _approach_and_refine(robot, litter):
    """Drive up beside the object, re-measuring it with litter/refine after every base move.

    The far-away estimate only sees the object's front face, and the wheels slip, so the
    grasp uses a measurement taken after the last base move.
    Returns (LitterObject to pick, True if the base needs no more moves).
    """
    from clean_sweep_interfaces.srv import RefineLitter

    client = robot.node.create_client(RefineLitter, "litter/refine")
    if not client.wait_for_service(timeout_sec=5.0):
        print("litter/refine not available (sim stub?): using the far-away estimate")
        return litter, False
    latest = [litter]

    def measure():
        res = _wait(client.call_async(RefineLitter.Request(id=litter.id)), 45.0)
        if res is None or not res.success:
            print(f"refine failed ({res.message if res else 'timed out'})")
            return None
        before = _base_point(robot, latest[0])
        latest[0] = res.object
        now = _base_point(robot, res.object)
        print(f"refined: {res.message}; moved {math.dist(before[:2], now[:2]) * 100:.1f} cm "
              f"from the previous estimate")
        return now

    robot.position_mode()
    _, settled = robot.approach(_base_point(robot, litter), measure)
    return latest[0], settled


def main():
    robot = make_robot("clean_sweep_demo_pick")
    try:
        _run(robot)
    except RobotRunstopped as e:
        raise SystemExit(str(e))
    finally:
        # Stop the spin thread now: from atexit it races Python's shutdown and prints a traceback.
        robot.shutdown()


def _run(robot):
    node = robot.node
    align = bool(_param(node, "align_base", True))

    if _param(node, "source", "manual") == "perception":
        robot.travel_pose()
        litter = _find_litter(robot, node, float(_param(node, "detect_timeout", 60.0)))
        far = _base_point(robot, litter)
        print(f"Target: id={litter.id} {litter.label} width={litter.width:.3f} "
              f"height={litter.height:.3f}, at ({far[0]:.3f}, {far[1]:.3f}) in base_link")
        # A missed grasp often pushes the object (paper especially), so each try re-measures
        # it and lines up again instead of grabbing at the old spot.
        tries = int(_param(node, "attempts", C.DEFAULT_RETRIES + 1))
        refined = False
        for attempt in range(1, tries + 1):
            settled = False
            if align:
                before = litter
                litter, settled = _approach_and_refine(robot, litter)
                refined = refined or litter is not before
            # Settled: grasp from here with the arm only (a blind base move would undo the
            # measurement). Otherwise let the pick line up the base itself.
            out = robot.pick_litter(litter, retries=0, align_base=align and not settled)
            out["attempts"] = attempt
            # Unconfirmed counts as a miss while tries are left: retrying beats asking.
            if (out["result"] not in (robot.GRASP_FAILED, robot.GRASP_UNCERTAIN, robot.NOT_FOUND)
                    or attempt == tries):
                break
            what = {robot.GRASP_FAILED: "missed", robot.GRASP_UNCERTAIN: "wasn't confirmed",
                    robot.NOT_FOUND: "didn't find it under the gripper"}[out["result"]]
            print(f"attempt {attempt}/{tries} {what}: re-measuring the object (it may have moved)")
        _record_pick(_param(node, "pick_log", "robot_logs/picks.jsonl"), robot, litter, far, refined,
                     out, _param(node, "note", ""))
    else:
        frame = _param(node, "frame", "base_link")
        point = (float(_param(node, "x", 0.0)), float(_param(node, "y", -0.55)),
                 float(_param(node, "z", 0.0)))
        floor = robot.to_base_frame(point, frame)
        out = robot.pick_object_at(floor, object_width=float(_param(node, "width", 0.066)),
                                   object_height=float(_param(node, "height", 0.12)),
                                   align_base=align)

    print(f"RESULT: {out['result']} after {out['attempts']} attempt(s). {out['message']}")
    if out["result"] == robot.GRASP_UNCERTAIN:
        # The gripper is still closed: whoever is watching can see if the object is in it.
        if input("Grasp not confirmed. Is the object in the gripper? Drop it in the tray? [y/N] "
                 ).lower() == "y":
            print("released:", robot.drop_in_tray())
            return
        raise SystemExit(out["message"])
    if out["result"] == robot.ERROR:
        raise SystemExit(out["message"])
    if out["result"] == robot.NEEDS_REPOSITION and out["reach"]:
        print(f"  drive the base by dx={out['reach']['dx']:.3f} m")
    if out["result"] == robot.SUCCESS and input("Drop it in the tray? [y/N] ").lower() == "y":
        print("released:", robot.drop_in_tray())
    if _param(node, "return_to_start", True):
        print("back at the start:", robot.return_to_start())


if __name__ == "__main__":
    main()

"""Search configured waypoints and deliver confirmed litter using Nav2 and Stretch."""

import math
import sys
from threading import Event

from clean_sweep_interfaces.msg import LitterObject, LitterObjectArray
from clean_sweep_interfaces.srv import RefineLitter, ScanForLitter, SetLitterState
from rclpy.signals import SignalHandlerOptions
import rclpy

from clean_sweep_manipulation import config as C
from clean_sweep_manipulation.demo_pick import _param
from clean_sweep_manipulation.geometry import grasp_width, transform_point
from clean_sweep_manipulation.navigation import Navigator, approach_pose
from clean_sweep_manipulation.robot_io import _wait, make_robot


def _poses(values, name):
    if len(values) % 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain finite [x, y, yaw] triples")
    return list(zip(values[::3], values[1::3], values[2::3]))


class Mission:
    def __init__(self, robot):
        self.robot = robot
        self.log = robot.node.get_logger()
        self.standoff = _param(robot.node, "item_standoff", 0.0)
        self.limit = _param(robot.node, "max_items", 5)
        timeout = _param(robot.node, "navigation_timeout", 90.0)
        if (not math.isfinite(self.standoff) or self.standoff <= 0
                or self.limit < 1 or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Set a measured positive item_standoff, max_items and navigation_timeout")
        self.waypoints = iter(_poses(_param(robot.node, "search_poses", []), "search_poses"))
        self.bins = {}
        for name in ("landfill", "recycling"):
            poses = _poses(_param(robot.node, f"{name}_pose", []), f"{name}_pose")
            if len(poses) > 1:
                raise ValueError(f"{name}_pose must contain a single [x, y, yaw]")
            if poses:
                self.bins[name] = poses[0]
        if "landfill" not in self.bins:
            raise ValueError("Set landfill_pose to a measured [x, y, yaw] in map")
        self.nav = Navigator(robot, _param(robot.node, "nav_action", "navigate_to_pose"), timeout)
        self.scan = self._client(ScanForLitter, "litter/scan")
        self.refine = self._client(RefineLitter, "litter/refine")
        self.set_state = self._client(SetLitterState, "litter/set_state")

    def _client(self, service, name):
        client = self.robot.node.create_client(service, name)
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"Required perception service {name} is unavailable")
        return client

    @staticmethod
    def _call(client, request, timeout=120.0):  # a head scan waits for slow detector frames
        result = _wait(client.call_async(request), timeout)
        if result is None:
            raise RuntimeError(f"{client.srv_name} timed out")
        return result

    def _state(self, target, state):
        result = self._call(self.set_state, SetLitterState.Request(id=target.id, state=state), 5.0)
        if not result.success:
            raise RuntimeError(f"Could not update litter {target.id}: {result.message}")

    def _transform(self, frame):
        tf = self.robot.io.lookup("map", frame)
        if tf is None:
            raise RuntimeError(f"No map transform for {frame}")
        return tf

    def _target(self):
        result = self._call(self.scan, ScanForLitter.Request(fresh_only=True))
        if not result.success:
            raise RuntimeError(f"Perception scan failed: {result.message}")
        base, _ = self._transform(C.BASE_FRAME)
        candidates = []
        for obj in result.objects:
            p = obj.position.point
            # Only use fixed-frame detections for navigation.
            if (obj.state != LitterObject.STATE_CONFIRMED
                    or obj.position.header.frame_id not in ("map", "odom")
                    or not all(math.isfinite(v) for v in (p.x, p.y, p.z, obj.width, obj.height))
                    or obj.width <= 0 or obj.height <= 0
                    or grasp_width(obj.width, obj.height, self.robot.grasp_mode)
                    > C.GRIPPER["max_open"]):
                continue
            frame = obj.position.header.frame_id
            point = (p.x, p.y, p.z)
            if frame != "map":
                point = transform_point(*self._transform(frame), point)
            candidates.append((obj, point))
        if candidates:
            obj, point = min(candidates, key=lambda candidate: math.dist(base[:2], candidate[1][:2]))
            return obj, approach_pose(point, base, self.standoff, self.robot.grasp_center_in_base()[0])
        return None

    def _deliver(self, target, pose):
        self._state(target, LitterObject.STATE_TARGETED)
        holding = False
        uncertain = False
        try:
            self.nav.go(pose)
            for _ in range(C.DEFAULT_RETRIES + 1):
                measured = self._call(self.refine, RefineLitter.Request(id=target.id))
                if not measured.success:
                    self.log.warning(f"Litter {target.id} could not be refined: {measured.message}")
                    return False
                out = self.robot.pick_litter(measured.object, retries=0, align_base=False)
                if out["result"] == self.robot.SUCCESS:
                    holding = True
                    break
                self.log.warning(f"Litter {target.id}: {out['result']} {out['message']}")
                if out["result"] == self.robot.GRASP_UNCERTAIN:
                    uncertain = True
                    raise RuntimeError(out["message"])
                if out["result"] == self.robot.ERROR:
                    raise RuntimeError(f"Manipulation failed: {out['message']}")
                if out["result"] not in (self.robot.GRASP_FAILED, self.robot.NOT_FOUND):
                    return False
            if not holding:
                return False
            self._state(target, LitterObject.STATE_PICKED)
            if not self.robot.carry_pose():
                raise RuntimeError("Could not move to the carry posture")
            self.nav.go(self.bins.get(target.bin, self.bins["landfill"]))
            if not self.robot.drop_in_bin(backup=0.0):
                raise RuntimeError("Bin delivery could not be confirmed; inspect the gripper and bin")
            if not self.robot.reset_for_next_pick():
                raise RuntimeError("Could not reset after delivery (see the warnings above)")
            return True
        finally:
            if not holding and not uncertain:
                unwinding = sys.exc_info()[0] is not None
                try:
                    self._state(target, LitterObject.STATE_FAILED)
                except RuntimeError as exc:
                    self.log.error(str(exc))
                    # Stop instead of selecting an object whose state is now uncertain.
                    if not unwinding:
                        raise

    def _wait_for_detections(self):
        received = Event()

        def on_frame(msg):
            if msg.header.frame_id in ("map", "odom"):
                received.set()

        sub = self.robot.node.create_subscription(
            LitterObjectArray, "litter/detections", on_frame, 10)
        try:
            if not received.wait(30.0):
                raise RuntimeError(
                    "No litter/detections frames in map or odom; check synchronized "
                    "color, aligned depth, camera info, and camera TF")
        finally:
            self.robot.node.destroy_subscription(sub)

    def run(self):
        self._transform(C.BASE_FRAME)
        self._wait_for_detections()
        if not self.robot.position_mode() or not self.robot.travel_pose():
            raise RuntimeError("Could not prepare Stretch for travel")
        delivered = 0
        while delivered < self.limit:
            selected = self._target()
            if selected is None:
                waypoint = next(self.waypoints, None)
                if waypoint is None:
                    break
                self.nav.go(waypoint)
            elif self._deliver(*selected):
                delivered += 1
                self.log.info(f"Delivered {delivered}/{self.limit} items")
            elif not self.robot.reset_for_next_pick():
                raise RuntimeError("Could not reset after a failed pickup (see the warnings above)")
        self.log.info(f"Mission finished: {delivered}/{self.limit} items delivered")


def main():
    # Keep ROS alive through Ctrl-C so the action can be cancelled and the driver mode restored.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        Mission(make_robot("clean_sweep_mission")).run()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Clean Sweep mission stopped: {exc}")

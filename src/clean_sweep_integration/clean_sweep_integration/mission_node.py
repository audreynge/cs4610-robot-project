

"""ROS 2 side of the Clean Sweep mission: connects MissionCore to Stretch, Nav2 and perception.

`RosPorts` turns each MissionPorts call into a real robot action (driver, Nav2 or a
perception service). `main()` reads parameters, runs preflight checks, runs the mission,
and prints a per-item report at the end.
"""

import math
import time

import rclpy
from rclpy.signals import SignalHandlerOptions

from clean_sweep_interfaces.msg import LitterObject, LitterObjectArray
from clean_sweep_interfaces.srv import RefineLitter, ScanForLitter, SetLitterState

from clean_sweep_manipulation import config as C
from clean_sweep_manipulation.demo_pick import _param
from clean_sweep_manipulation.geometry import transform_point
from clean_sweep_manipulation.navigation import Navigator, approach_pose
from clean_sweep_manipulation.robot_io import _wait, make_robot

from clean_sweep_integration.mission_core import MissionCore, Phase, Target


class RosPorts:
    """Implements MissionPorts using the team's real robot code."""

    def __init__(self, robot, nav, standoff):
        """Store the robot and Nav2 helpers and connect to the three perception services.
        Raises RuntimeError if any service doesn't appear within 10 s."""
        self.robot = robot         # StretchControl from make_robot()
        self.nav = nav              # Navigator (Nav2)
        self.standoff = standoff    # item_standoff from the yaml
        self._logger = robot.node.get_logger()

        self._scan_srv = self._client(ScanForLitter, "litter/scan")
        self._refine_srv = self._client(RefineLitter, "litter/refine")
        self._state_srv = self._client(SetLitterState, "litter/set_state")

    # ---- simple pass-throughs ----
    def log(self, msg):
        """Write a mission message to the ROS log (info level)."""
        self._logger.info(msg)

    def now(self):
        """Seconds from a clock that never jumps backwards; only differences matter."""
        return time.monotonic()

    def travel_pose(self):
        """Tuck the arm and lift into the safe pose for driving. True on success."""
        return bool(self.robot.travel_pose())

    def drive(self, dx):
        """Drive the base straight by dx metres (negative = backwards). True on success."""
        return bool(self.robot.drive_base(dx))

    def drop(self):
        """Open the gripper over the bin. True if the gripper is confirmed empty after."""
        return bool(self.robot.drop_in_bin(backup=0.0))   # Nav2 already parked beside the bin

    def navigate(self, pose):
        """Send a Nav2 goal to (x, y, yaw) in map and wait for it. False if Nav2 fails.

        If the driver is stuck in position mode the error is re-raised, so the core
        aborts instead of trying the next waypoint.
        """
        try:
            self.nav.go(pose)
            return True
        except RuntimeError as exc:
            if "position mode" in str(exc):
                raise          # driver stuck in the wrong mode: let the core abort
            self._logger.warning(f"Navigation to {pose} failed: {exc}")
            return False

    def pick(self, obj):
        """Try one pick of the LitterObject and return (result_code, info).

        Retries and base alignment are turned off here because the core handles them
        (GRASP_FAILED -> try again, NEEDS_REPOSITION -> REPARK). For NEEDS_REPOSITION,
        info["dx"] is how far to drive the base to bring the item into reach.
        """
        out = self.robot.pick_litter(obj, retries=0, align_base=False)
        info = {"message": out.get("message", "")}
        if out["result"] == self.robot.NEEDS_REPOSITION:
            info["dx"] = out.get("reach", {}).get("dx", 0.0)
        return out["result"], info

    # ---- helpers ----
    def _client(self, srv_type, name):
        """Create a service client and wait up to 10 s for the server to appear."""
        client = self.robot.node.create_client(srv_type, name)
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"Perception service {name} is unavailable")
        return client

    @staticmethod
    def _call(client, request, timeout=120.0):   # a head scan waits for slow detector frames
        """Call a service and wait for the response. Raises RuntimeError on timeout."""
        result = _wait(client.call_async(request), timeout)
        if result is None:
            raise RuntimeError(f"{client.srv_name} timed out")
        return result

    def _map_tf(self, frame):
        """Look up the transform from `frame` into map, as ((x, y, z), (qx, qy, qz, qw)).
        Raises RuntimeError if TF doesn't have it (e.g. no map/localization yet)."""
        tf = self.robot.io.lookup("map", frame)
        if tf is None:
            raise RuntimeError(f"No map transform for {frame}")
        return tf

    # ---- perception + pose ports ----
    _STATES = {   # core's state names -> LitterObject message constants
        "TARGETED": LitterObject.STATE_TARGETED,
        "PICKED": LitterObject.STATE_PICKED,
        "FAILED": LitterObject.STATE_FAILED,
    }

    def robot_pose(self):
        """Where the robot base is in map, as (x, y, yaw). Yaw comes from the quaternion."""
        (x, y, _), (qx, qy, qz, qw) = self._map_tf(C.BASE_FRAME)
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return (x, y, yaw)

    def set_state(self, item_id, state):
        """Tell perception's registry an item is now TARGETED, PICKED or FAILED.
        Returns False (and logs a warning) if the registry refuses."""
        request = SetLitterState.Request(id=item_id, state=self._STATES[state])
        result = self._call(self._state_srv, request, 5.0)
        if not result.success:
            self._logger.warning(f"set_state {item_id} {state}: {result.message}")
        return bool(result.success)

    def refine(self, target):
        """Ask perception for a fresh, close-up measurement of the target now that the
        robot is parked beside it. Returns the updated LitterObject, or None if lost."""
        result = self._call(self._refine_srv, RefineLitter.Request(id=target.item_id))
        if not result.success:
            self._logger.warning(f"Refine {target.item_id} failed: {result.message}")
            return None
        return result.object

    def find_target(self):
        """Scan with the head camera and return the closest pickable item as a Target.

        Skips items that aren't CONFIRMED, aren't in map/odom, have non-finite numbers,
        or are wider than the gripper opens. The chosen item's position is put in map,
        and its park pose is computed so the arm can reach it. Returns None if nothing
        qualifies; raises RuntimeError if the scan itself fails.
        """
        # Filtering adapted from Oscar's mission.py _target().
        result = self._call(self._scan_srv, ScanForLitter.Request(fresh_only=True))
        if not result.success:
            raise RuntimeError(f"Perception scan failed: {result.message}")
        base, _ = self._map_tf(C.BASE_FRAME)
        best = None
        for obj in result.objects:
            p = obj.position.point
            frame = obj.position.header.frame_id
            if (obj.state != LitterObject.STATE_CONFIRMED
                    or frame not in ("map", "odom")
                    or not all(math.isfinite(v) for v in (p.x, p.y, p.z, obj.width, obj.height))
                    or not 0 < obj.width <= C.GRIPPER["max_open"] or obj.height <= 0):
                continue
            point = (p.x, p.y, p.z)
            if frame != "map":
                point = transform_point(*self._map_tf(frame), point)
            dist = math.dist(base[:2], point[:2])
            if best is None or dist < best[0]:
                best = (dist, obj, point)
        if best is None:
            return None
        _, obj, point = best
        arm_x = self.robot.grasp_center_in_base()[0]
        park = approach_pose(point, base, self.standoff, arm_x)
        return Target(obj.id, obj.label, obj.bin, park, obj)

def _poses(values, name):
    """Split a flat parameter list [x, y, yaw, x, y, yaw, ...] into (x, y, yaw) tuples.
    Raises ValueError if the length isn't a multiple of 3 or a value isn't finite."""
    # From Oscar's mission.py: flat [x, y, yaw, ...] list -> list of (x, y, yaw).
    if len(values) % 3 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain finite [x, y, yaw] triples")
    return list(zip(values[::3], values[1::3], values[2::3]))


def _wait_for_detections(node, timeout=30.0):
    """Preflight: make sure perception is publishing in a fixed frame before moving.

    Waits up to `timeout` seconds for one litter/detections message in map or odom
    (any number of objects, even zero). Raises RuntimeError if none arrives.
    """
    from threading import Event
    received = Event()

    def on_frame(msg):
        """Subscription callback: note that a usable detections message arrived."""
        if msg.header.frame_id in ("map", "odom"):
            received.set()

    sub = node.create_subscription(LitterObjectArray, "litter/detections", on_frame, 10)
    try:
        if not received.wait(timeout):
            raise RuntimeError("No litter/detections in map or odom; check the cameras and TF")
    finally:
        node.destroy_subscription(sub)


def _read_params(node):
    """Read and check the mission's ROS parameters; return them as a dict.

    item_standoff, max_items and navigation_timeout must be positive, and landfill_pose
    must be set (recycling_pose is optional). Raises ValueError for anything missing
    or invalid, so the mission refuses to start rather than drive with bad numbers.
    """
    standoff = _param(node, "item_standoff", 0.0)
    max_items = _param(node, "max_items", 5)
    timeout = _param(node, "navigation_timeout", 90.0)
    if not (math.isfinite(standoff) and standoff > 0 and max_items >= 1
            and math.isfinite(timeout) and timeout > 0):
        raise ValueError("Set a measured positive item_standoff, max_items and navigation_timeout")
    bins = {}
    for name in ("landfill", "recycling"):
        poses = _poses(_param(node, f"{name}_pose", []), f"{name}_pose")
        if len(poses) > 1:
            raise ValueError(f"{name}_pose must be a single [x, y, yaw]")
        if poses:
            bins[name] = poses[0]
    if "landfill" not in bins:
        raise ValueError("Set landfill_pose to a measured [x, y, yaw] in map")
    return {
        "standoff": standoff,
        "timeout": timeout,
        "nav_action": _param(node, "nav_action", "navigate_to_pose"),
        "search_poses": _poses(_param(node, "search_poses", []), "search_poses"),
        "bins": bins,
        "max_items": max_items,
        "max_grasp_tries": _param(node, "max_grasp_tries", 3),
        "max_reparks": _param(node, "max_reparks", 2),
    }


def main():
    """Entry point: set up the robot, run preflight checks, run the mission, report.

    Preflight checks the map transform, that perception is publishing, and that the
    driver is in position mode. The per-item report always prints, even after Ctrl-C
    or an error. Exit code: 0 if DONE, 1 if ABORT, 130 on Ctrl-C.
    """
    # Keep ROS alive through Ctrl-C so Nav2 goals get cancelled and position mode restored.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    core = None
    try:
        robot = make_robot("clean_sweep_integration_mission")
        p = _read_params(robot.node)
        nav = Navigator(robot, p["nav_action"], p["timeout"])
        ports = RosPorts(robot, nav, p["standoff"])

        # preflight: map TF, perception frames, driver in position mode
        ports.robot_pose()
        _wait_for_detections(robot.node)
        if not robot.position_mode():
            raise RuntimeError("Could not switch Stretch to position mode")

        core = MissionCore(ports, p["search_poses"], p["bins"],
                           max_items=p["max_items"],
                           max_grasp_tries=p["max_grasp_tries"],
                           max_reparks=p["max_reparks"])
        core.run()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Clean Sweep mission could not start: {exc}")
    finally:
        if core is not None:
            print(f"\n=== Mission {core.summary()} ===")
            for r in core.results:
                print(f"  item {r.item_id} ({r.label} -> {r.bin}): {r.outcome}, "
                      f"{r.attempts} grasps, {r.reparks} reparks, {r.seconds:.1f} s"
                      + (f"  [{r.reason}]" if r.reason else ""))
            if core.abort_reason:
                print(f"  aborted: {core.abort_reason}")
    if core.phase is Phase.ABORT:
        raise SystemExit(1)
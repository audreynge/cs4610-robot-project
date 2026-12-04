"""Clean Sweep mission state machine (ROS-free): decides what Stretch does next."""

from enum import Enum, auto
from dataclasses import dataclass
from typing import Any, Optional, Protocol


class Phase(Enum):
    START = auto()        # save start pose, check perception, travel pose
    SEARCH = auto()       # scan for litter; go to next waypoint if none
    APPROACH = auto()     # mark target, navigate to park pose beside it
    GRASP = auto()        # refine position, try to pick it up
    REPARK = auto()       # nudge the base when parked slightly off
    DELIVER = auto()      # carry to the bin and drop it
    SKIP = auto()         # give up on this item, mark FAILED
    RETURN_HOME = auto()  # drive back to the start pose
    DONE = auto()         # finished normally
    ABORT = auto()        # stopped for safety (e.g. unsure if holding something)

@dataclass
class ItemResult:
    item_id: int
    label: str            # bottle, can, cup, paper, other
    bin: str              # recycling or landfill
    outcome: str          # "delivered", "skipped" or "aborted"
    attempts: int = 0     # grasp attempts
    reparks: int = 0      # base nudges
    seconds: float = 0.0  # from APPROACH start to end of DELIVER/SKIP
    reason: str = ""      # why it was skipped/aborted (empty if delivered)

@dataclass
class Target:
    item_id: int
    label: str
    bin: str
    park_pose: tuple      # (x, y, yaw) in map, where to park beside it
    obj: Any = None       # raw LitterObject; the core passes it through untouched


class MissionPorts(Protocol):
    """Everything the core needs from the robot. mission_node.py implements it; tests fake it."""

    def robot_pose(self) -> tuple: ...                 # (x, y, yaw) in map
    def find_target(self) -> Optional[Target]: ...     # scan + pick closest, or None
    def refine(self, target: Target) -> Any: ...       # fresh object up close, or None if lost
    def pick(self, obj: Any) -> tuple: ...             # (result_code, info), e.g. ("NEEDS_REPOSITION", {"dx": 0.04})
    def drive(self, dx: float) -> bool: ...            # nudge base forward/back
    def navigate(self, pose: tuple) -> bool: ...       # Nav2 to (x, y, yaw); False on failure
    def travel_pose(self) -> bool: ...                 # arm tucked for driving
    def drop(self) -> bool: ...                        # drop in bin, True if confirmed empty
    def set_state(self, item_id: int, state: str) -> bool: ...  # "TARGETED", "PICKED", "FAILED"
    def log(self, msg: str) -> None: ...
    def now(self) -> float: ...                        # seconds, for timing

TERMINAL = (Phase.DONE, Phase.ABORT)


class MissionCore:
    def __init__(self, ports, search_poses, bins, max_items=5,
                 max_grasp_tries=3, max_reparks=2, max_steps=1000):
        if "landfill" not in bins:
            raise ValueError("bins needs a 'landfill' pose")
        self.ports = ports
        self.waypoints = iter(search_poses)   # used up one at a time by SEARCH
        self.bins = bins                      # {"landfill": (x, y, yaw), "recycling": ...}
        self.max_items = max_items
        self.max_grasp_tries = max_grasp_tries
        self.max_reparks = max_reparks
        self.max_steps = max_steps

        # remembered between phases
        self.phase = Phase.START
        self.start_pose = None
        self.target = None          # Target we're going after
        self.measured = None        # refined object for the current grasp
        self.attempts = 0
        self.reparks = 0
        self.item_started = 0.0
        self.delivered = 0
        self.results = []
        self.abort_reason = ""
        self.skip_reason = ""
        self.repark_dx = 0.0

        self._handlers = {
            Phase.START: self._start,
            Phase.SEARCH: self._search,
            Phase.APPROACH: self._approach,
            Phase.GRASP: self._grasp,
            Phase.REPARK: self._repark,
            Phase.DELIVER: self._deliver,
            Phase.SKIP: self._skip,
            Phase.RETURN_HOME: self._return_home,
        }

    def run(self):
        steps = 0
        while self.phase not in TERMINAL:
            steps += 1
            if steps > self.max_steps:
                self._abort(f"gave up after {self.max_steps} steps")
                break
            try:
                nxt = self._handlers[self.phase]()
            except Exception as exc:          # any port failure → safe stop, not a crash
                self._abort(f"{self.phase.name} raised: {exc}")
                break
            if nxt is not self.phase:
                self.ports.log(f"{self.phase.name} -> {nxt.name}")
            self.phase = nxt
        self.ports.log(f"Mission {self.summary()}")
        return self.results

    def _abort(self, reason):
        self.abort_reason = reason
        self.ports.log(f"ABORT: {reason}")
        if self.target is not None:
            self._finish_item("aborted", reason)
        self.phase = Phase.ABORT
        return Phase.ABORT

    def _finish_item(self, outcome, reason=""):
        t = self.target
        self.results.append(ItemResult(
            item_id=t.item_id, label=t.label, bin=t.bin, outcome=outcome,
            attempts=self.attempts, reparks=self.reparks,
            seconds=self.ports.now() - self.item_started, reason=reason))
        self.target = None
        self.measured = None

    def _start(self):
        self.start_pose = self.ports.robot_pose()
        if not self.ports.travel_pose():
            return self._abort("could not reach travel pose")
        self.ports.log(f"Start pose: {self.start_pose}")
        return Phase.SEARCH

    def _search(self):
        if self.delivered >= self.max_items:
            return Phase.RETURN_HOME

        target = self.ports.find_target()
        if target is not None:
            self.target = target
            self.attempts = 0
            self.reparks = 0
            self.item_started = self.ports.now()
            self.ports.log(f"Target {target.item_id} ({target.label})")
            return Phase.APPROACH

        waypoint = next(self.waypoints, None)
        if waypoint is None:
            return Phase.RETURN_HOME
        if not self.ports.navigate(waypoint):
            self.ports.log(f"Could not reach waypoint {waypoint}, trying the next one")
        return Phase.SEARCH

    def _approach(self):
        t = self.target
        if not self.ports.set_state(t.item_id, "TARGETED"):
            return self._abort(f"could not mark item {t.item_id} TARGETED")
        if not self.ports.navigate(t.park_pose):
            self.skip_reason = "could not reach park pose"
            return Phase.SKIP
        return Phase.GRASP

    def _skip(self):
        item_id = self.target.item_id
        reason = self.skip_reason
        self.ports.log(f"Skipping item {item_id}: {reason}")
        self._finish_item("skipped", reason)          # record first, so the data isn't lost
        if not self.ports.set_state(item_id, "FAILED"):
            return self._abort(f"could not mark item {item_id} FAILED")
        if not self.ports.travel_pose():
            return self._abort("could not reach travel pose after skip")
        return Phase.SEARCH

    def _grasp(self):
        t = self.target
        self.measured = self.ports.refine(t)
        if self.measured is None:
            self.skip_reason = "lost the item when refining"
            return Phase.SKIP

        code, info = self.ports.pick(self.measured)
        if code in ("SUCCESS", "GRASP_FAILED"):
            self.attempts += 1                     # only real grasps count
        self.ports.log(f"Item {t.item_id}: {code} "
                       f"(grasps {self.attempts}/{self.max_grasp_tries})")

        if code == "SUCCESS":
            return Phase.DELIVER
        if code == "GRASP_FAILED":
            if self.attempts >= self.max_grasp_tries:
                self.skip_reason = f"grasp failed {self.attempts} times"
                return Phase.SKIP
            return Phase.GRASP                     # refine and try again
        if code == "NEEDS_REPOSITION":
            if self.reparks >= self.max_reparks:
                self.skip_reason = f"still out of reach after {self.reparks} reparks"
                return Phase.SKIP
            self.repark_dx = info.get("dx", 0.0)
            return Phase.REPARK
        if code == "TOO_LARGE":
            self.skip_reason = "too large for the gripper"
            return Phase.SKIP
        # GRASP_UNCERTAIN, ERROR, or unknown: not sure what the gripper is holding
        return self._abort(f"pick returned {code}: {info.get('message', '')}")

    def _repark(self):
        dx = self.repark_dx
        if abs(dx) < 0.005:
            self.skip_reason = "out of reach sideways; a forward/back nudge won't fix it"
            return Phase.SKIP
        self.reparks += 1
        self.ports.log(f"Repark {self.reparks}: driving {dx:+.3f} m")
        if not self.ports.drive(dx):
            self.skip_reason = "could not nudge the base"
            return Phase.SKIP
        return Phase.GRASP


    def _deliver(self):
        t = self.target
        if not self.ports.set_state(t.item_id, "PICKED"):
            self.ports.log(f"Warning: could not mark item {t.item_id} PICKED")  # still holding it, keep going
        if not self.ports.travel_pose():
            return self._abort("could not reach carry pose while holding an item")
        bin_pose = self.bins.get(t.bin, self.bins["landfill"])
        if not self.ports.navigate(bin_pose):
            return self._abort(f"could not reach the {t.bin} bin while holding an item")
        if not self.ports.drop():
            return self._abort("drop not confirmed; check the gripper and bin")
        self.delivered += 1
        self._finish_item("delivered")
        if not self.ports.travel_pose():
            return self._abort("could not restore travel pose after drop")
        self.ports.log(f"Delivered {self.delivered}/{self.max_items}")
        return Phase.SEARCH

    def _return_home(self):
        if self.start_pose is None:
            return Phase.DONE
        if not self.ports.travel_pose():
            return self._abort("could not reach travel pose before returning home")
        if not self.ports.navigate(self.start_pose):
            return self._abort("could not drive back to the start pose")
        self.ports.log("Back at start pose")
        return Phase.DONE

    def summary(self):
        counts = {o: sum(r.outcome == o for r in self.results)
                  for o in ("delivered", "skipped", "aborted")}
        times = [r.seconds for r in self.results if r.outcome == "delivered"]
        avg = sum(times) / len(times) if times else 0.0
        return (f"{self.phase.name}: {counts['delivered']} delivered, "
                f"{counts['skipped']} skipped, {counts['aborted']} aborted, "
                f"avg {avg:.1f} s/item")

    # ---- phase handlers (stubs for now, filled in next steps) ----

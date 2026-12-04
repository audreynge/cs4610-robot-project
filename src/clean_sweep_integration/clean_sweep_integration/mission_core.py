"""Clean Sweep mission state machine (ROS-free): decides what Stretch does next.

The mission is a loop over phases (see `Phase`). Each phase has a handler method on
`MissionCore` that does one step of work through the robot "ports" and returns the next
phase. All robot access goes through `MissionPorts`, so this file has no ROS imports and
can be unit-tested with a fake robot (see test/test_mission_core.py).
"""

from enum import Enum, auto
from dataclasses import dataclass
from typing import Any, Optional, Protocol


class Phase(Enum):
    """The steps of the mission. MissionCore is always in exactly one of these."""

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
    """What happened to one item. One is added to MissionCore.results per item tried."""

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
    """The item the mission is currently going after, as returned by find_target()."""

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

TERMINAL = (Phase.DONE, Phase.ABORT)   # phases that end the run() loop


class MissionCore:
    """Runs the litter-pickup mission: search, approach, grasp, deliver, repeat, go home."""

    def __init__(self, ports, search_poses, bins, max_items=5,
                 max_grasp_tries=3, max_reparks=2, max_steps=1000):
        """Set up the mission. Nothing moves until run() is called.

        ports: object implementing MissionPorts (real robot or a test fake).
        search_poses: (x, y, yaw) waypoints to drive to when no litter is in view.
        bins: {"landfill": pose, "recycling": pose}; landfill is required and is the
            fallback for any bin name that has no pose.
        max_items: stop and go home after delivering this many items.
        max_grasp_tries: grasp attempts on one item before skipping it.
        max_reparks: base nudges on one item before skipping it.
        max_steps: safety limit on phase steps, so a loop can't run forever.
        """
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

        # which method runs for each phase; DONE and ABORT have none (they end the loop)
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
        """Run the mission until DONE or ABORT, and return the list of ItemResults.

        Each loop calls the handler for the current phase, which returns the next phase.
        Any exception from a port becomes an ABORT instead of a crash, and the loop also
        aborts if it takes more than max_steps steps. A summary is logged at the end.
        """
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
        """Stop the mission for safety: save the reason, record the current item as
        "aborted" (if there is one), and switch to ABORT. Returns Phase.ABORT so a
        handler can `return self._abort(...)`."""
        self.abort_reason = reason
        self.ports.log(f"ABORT: {reason}")
        if self.target is not None:
            self._finish_item("aborted", reason)
        self.phase = Phase.ABORT
        return Phase.ABORT

    def _finish_item(self, outcome, reason=""):
        """Add an ItemResult for the current target (outcome, attempts, reparks, time
        taken) and clear the target so the next search starts fresh."""
        t = self.target
        self.results.append(ItemResult(
            item_id=t.item_id, label=t.label, bin=t.bin, outcome=outcome,
            attempts=self.attempts, reparks=self.reparks,
            seconds=self.ports.now() - self.item_started, reason=reason))
        self.target = None
        self.measured = None

    # ---- phase handlers: each does one step and returns the next Phase ----

    def _start(self):
        """START: remember where the robot is (to return there at the end) and tuck the
        arm into the travel pose. Aborts if the arm can't get there."""
        self.start_pose = self.ports.robot_pose()
        if not self.ports.travel_pose():
            return self._abort("could not reach travel pose")
        self.ports.log(f"Start pose: {self.start_pose}")
        return Phase.SEARCH

    def _search(self):
        """SEARCH: look for litter from where the robot is.

        - Already delivered max_items: go home.
        - Found a target: reset the per-item counters and go to APPROACH.
        - Nothing found: drive to the next search waypoint and search again there.
          A waypoint that can't be reached is skipped. Out of waypoints: go home.
        """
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
        """APPROACH: mark the item TARGETED in perception's registry, then drive to the
        park pose beside it. Can't reach it: SKIP. Can't mark it: ABORT."""
        t = self.target
        if not self.ports.set_state(t.item_id, "TARGETED"):
            return self._abort(f"could not mark item {t.item_id} TARGETED")
        if not self.ports.navigate(t.park_pose):
            self.skip_reason = "could not reach park pose"
            return Phase.SKIP
        return Phase.GRASP

    def _skip(self):
        """SKIP: give up on the current item (reason is in self.skip_reason). Record it as
        "skipped", mark it FAILED so perception stops offering it, tuck the arm, and go
        back to SEARCH for the next item."""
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
        """GRASP: get a fresh, close-up measurement of the item, then try to pick it.

        What happens next depends on the pick result code:
        - SUCCESS: DELIVER.
        - GRASP_FAILED: try again (refine + pick), or SKIP after max_grasp_tries.
        - NEEDS_REPOSITION: REPARK by info["dx"], or SKIP after max_reparks.
        - TOO_LARGE: SKIP (doesn't count as a grasp attempt).
        - anything else (GRASP_UNCERTAIN, ERROR, ...): ABORT, because we don't know
          whether the gripper is holding something.
        Losing the item during refine also means SKIP.
        """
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
        """REPARK: drive the base forward/back by the dx the pick asked for, then GRASP
        again. If dx is ~0 the item is off to the side, which driving straight can't fix,
        so SKIP. Also SKIP if the base won't move."""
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
        """DELIVER: the item is in the gripper. Mark it PICKED, tuck the arm, drive to its
        bin (landfill if its bin has no pose), drop it, count it, and go back to SEARCH.

        Any failure while holding the item ABORTs instead of skipping, so the robot never
        wanders off with something in its gripper. Failing to mark PICKED only warns.
        """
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
        """RETURN_HOME: tuck the arm and drive back to the pose saved in START, then DONE.
        Aborts if either step fails."""
        if self.start_pose is None:
            return Phase.DONE
        if not self.ports.travel_pose():
            return self._abort("could not reach travel pose before returning home")
        if not self.ports.navigate(self.start_pose):
            return self._abort("could not drive back to the start pose")
        self.ports.log("Back at start pose")
        return Phase.DONE

    def summary(self):
        """One-line report: final phase, how many items were delivered/skipped/aborted,
        and the average time per delivered item."""
        counts = {o: sum(r.outcome == o for r in self.results)
                  for o in ("delivered", "skipped", "aborted")}
        times = [r.seconds for r in self.results if r.outcome == "delivered"]
        avg = sum(times) / len(times) if times else 0.0
        return (f"{self.phase.name}: {counts['delivered']} delivered, "
                f"{counts['skipped']} skipped, {counts['aborted']} aborted, "
                f"avg {avg:.1f} s/item")

"""Tests for the ROS-free mission state machine."""

from clean_sweep_integration.mission_core import MissionCore, Phase, Target

HOME = (0.0, 0.0, 0.0)
BINS = {"landfill": (3.0, 0.0, 0.0), "recycling": (3.0, 1.0, 0.0)}


def can(item_id=1):
    """A recycling can target with a fixed park pose."""
    return Target(item_id, "can", "recycling", (1.0, 0.2, 0.0))


class FakePorts:
    """Scripted stand-in for the robot. Records every call so tests can check them."""

    def __init__(self, targets=(), picks=(), nav_fails=(), drop_ok=True, refine_ok=True):
        self.targets = list(targets)       # handed out in order by find_target
        self.picks = list(picks)           # pick results in order; SUCCESS once they run out
        self.nav_fails = set(nav_fails)    # poses where navigate returns False
        self.drop_ok = drop_ok
        self.refine_ok = refine_ok
        self.navs, self.states, self.drives, self.logs = [], [], [], []
        self.clock = 0.0

    def robot_pose(self):
        return HOME

    def travel_pose(self):
        return True

    def find_target(self):
        return self.targets.pop(0) if self.targets else None

    def refine(self, target):
        return "fresh" if self.refine_ok else None

    def pick(self, obj):
        return self.picks.pop(0) if self.picks else ("SUCCESS", {})

    def drive(self, dx):
        self.drives.append(dx)
        return True

    def navigate(self, pose):
        self.navs.append(pose)
        return pose not in self.nav_fails

    def drop(self):
        return self.drop_ok

    def set_state(self, item_id, state):
        self.states.append((item_id, state))
        return True

    def log(self, msg):
        self.logs.append(msg)

    def now(self):
        self.clock += 10.0
        return self.clock


def run(ports, **kwargs):
    """Build a MissionCore on the fake ports, run it to the end, and return it."""
    core = MissionCore(ports, kwargs.pop("search_poses", []), BINS, **kwargs)
    core.run()
    return core


def test_delivers_item_to_its_bin_and_returns_home():
    ports = FakePorts(targets=[can()])
    core = run(ports)
    assert core.phase is Phase.DONE
    assert [r.outcome for r in core.results] == ["delivered"]
    assert BINS["recycling"] in ports.navs
    assert ports.navs[-1] == HOME
    assert (1, "PICKED") in ports.states


def test_unreachable_item_is_skipped_and_mission_continues():
    first = can(1)
    second = Target(2, "paper", "landfill", (0.5, 1.0, 0.0))
    ports = FakePorts(targets=[first, second], nav_fails=[first.park_pose])
    core = run(ports)
    assert [r.outcome for r in core.results] == ["skipped", "delivered"]
    assert (1, "FAILED") in ports.states
    assert core.phase is Phase.DONE


def test_grasp_gives_up_after_max_tries():
    ports = FakePorts(targets=[can()], picks=[("GRASP_FAILED", {})] * 3)
    core = run(ports)
    result = core.results[0]
    assert result.outcome == "skipped"
    assert result.attempts == 3
    assert "3 times" in result.reason


def test_uncertain_grasp_aborts_and_records_item():
    ports = FakePorts(targets=[can()], picks=[("GRASP_UNCERTAIN", {"message": "slipped?"})])
    core = run(ports)
    assert core.phase is Phase.ABORT
    assert core.results[0].outcome == "aborted"
    assert ports.navs == [can().park_pose]   # drove to the item, never to a bin or home


def test_reposition_then_success():
    ports = FakePorts(targets=[can()],
                      picks=[("NEEDS_REPOSITION", {"dx": 0.04}), ("SUCCESS", {})])
    core = run(ports)
    assert ports.drives == [0.04]
    assert core.results[0].outcome == "delivered"
    assert core.results[0].reparks == 1


def test_sideways_reposition_is_skipped_without_driving():
    ports = FakePorts(targets=[can()], picks=[("NEEDS_REPOSITION", {"dx": 0.0})])
    core = run(ports)
    assert ports.drives == []
    assert core.results[0].outcome == "skipped"
    assert "sideways" in core.results[0].reason


def test_too_large_is_skipped_without_a_grasp_attempt():
    ports = FakePorts(targets=[can()], picks=[("TOO_LARGE", {})])
    core = run(ports)
    assert core.results[0].outcome == "skipped"
    assert core.results[0].attempts == 0


def test_lost_item_on_refine_is_skipped():
    ports = FakePorts(targets=[can()], refine_ok=False)
    core = run(ports)
    assert core.results[0].outcome == "skipped"


def test_unconfirmed_drop_aborts_at_the_bin():
    ports = FakePorts(targets=[can()], drop_ok=False)
    core = run(ports)
    assert core.phase is Phase.ABORT
    assert core.results[0].outcome == "aborted"
    assert ports.navs[-1] == BINS["recycling"]   # stopped at the bin, didn't drive home


def test_searches_waypoints_then_goes_home():
    waypoints = [(2.0, 0.0, 0.0), (2.0, 2.0, 0.0)]
    ports = FakePorts()
    core = run(ports, search_poses=waypoints)
    assert ports.navs == waypoints + [HOME]
    assert core.phase is Phase.DONE


def test_stops_after_max_items():
    ports = FakePorts(targets=[can(1), can(2), can(3)])
    core = run(ports, max_items=2)
    assert core.delivered == 2
    assert len(ports.targets) == 1               # third item never taken


def test_port_error_aborts_instead_of_crashing():
    ports = FakePorts(targets=[can()])

    def broken_nav(pose):
        raise RuntimeError("nav server died")

    ports.navigate = broken_nav
    core = run(ports)
    assert core.phase is Phase.ABORT
    assert "nav server died" in core.abort_reason


def test_loop_guard_stops_a_target_that_keeps_coming_back():
    stuck = can()
    ports = FakePorts(nav_fails=[stuck.park_pose])
    ports.find_target = lambda: stuck            # perception ignores FAILED and offers it forever
    core = run(ports, max_steps=50)
    assert core.phase is Phase.ABORT
    assert "50 steps" in core.abort_reason
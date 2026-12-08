"""Manipulation logic: lift, arm, wrist, gripper, pick and bin drop.

No ROS imports: every robot interaction goes through an `io` object
(robot_io.RosStretchIO on the robot/sim, a fake in the tests), so the whole pick
sequence is covered by `./run.sh --test`.

The `io` object must provide:
    move(pose: dict[str, float], efforts: dict[str, float] | None = None) -> bool   (blocking)
    joint(name) -> (position, velocity, effort)
    joint_names() -> list[str]
    lookup(target_frame, source_frame) -> ((tx, ty, tz), (qx, qy, qz, qw)) or None
    switch_mode(name) -> bool          ("position" | "navigation")
    stow() -> bool
    sleep(seconds)
    log(level, message)                ("info" | "warn" | "error")
"""

import math

from clean_sweep_manipulation import config as C
from clean_sweep_manipulation import geometry as G


class RobotRunstopped(Exception):
    """The driver refuses every motion while the runstop is on; stop instead of retrying."""


class StretchControl:

    # Result codes the state machine branches on.
    SUCCESS = "SUCCESS"                    # object in the gripper, in the carry pose (carry_pose)
    GRASP_FAILED = "GRASP_FAILED"          # tried 1 + retries times; nothing in the gripper
    GRASP_UNCERTAIN = "GRASP_UNCERTAIN"    # may be holding; stop with the gripper closed
    NEEDS_REPOSITION = "NEEDS_REPOSITION"  # not beside the arm / out of reach: see result["reach"]
    TOO_LARGE = "TOO_LARGE"                # wider than the gripper opens: skip it
    ERROR = "ERROR"                        # e.g. no TF to the object's frame: see result["message"]
    NOT_FOUND = "NOT_FOUND"                # wrist camera never saw it under the gripper: nothing
                                           # closed, gripper empty; re-measure and try again

    def __init__(self, io, grasp_mode=C.GRASP_MODE):
        self.io = io
        self.grasp_mode = grasp_mode
        self._base_moves = []   # (joint, amount) of each base move, so return_to_start can undo them
        self.last_pick = {}     # what the latest pick did, for demo_pick's per-pick log
        # True from closing on an object until a release is confirmed: the gripper may be
        # holding something, so the next pick puts it down before opening. Remembered rather
        # than read from the fingers, because an open gripper also reads "stopped short".
        self.may_hold = False
        self._target_width = None   # width of the object being picked: filters wrist depth blobs
        # This attempt: did the wrist camera report at all, and did it ever match the object?
        self._wrist_looked = False
        self._wrist_found = False

    # ------------------------------------------------------------ logging
    def _info(self, msg):
        self.io.log("info", msg)

    def _warn(self, msg):
        self.io.log("warn", msg)

    # ------------------------------------------------------------- modes
    def position_mode(self):
        return self.io.switch_mode("position")

    def navigation_mode(self):
        return self.io.switch_mode("navigation")

    # ------------------------------------------------------- reading state
    def joint(self, name):
        return self.io.joint(name)

    def lift_height(self):
        return self.io.joint(C.LIFT)[0]

    def arm_extension(self):
        """Total telescoping arm extension (m)."""
        if C.ARM in self.io.joint_names():
            return self.io.joint(C.ARM)[0]
        return sum(self.io.joint(n)[0] for n in C.ARM_SEGMENTS)

    def gripper_finger(self):
        """(position, effort) of the left finger."""
        pos, _, eff = self.io.joint(C.GRIPPER_FINGER)
        return pos, eff

    def grasp_center_in_base(self):
        """Current (x, y, z) of the point between the fingertips, in base_link."""
        tf = self.io.lookup(C.BASE_FRAME, C.GRASP_FRAME)
        if tf is None:
            raise RuntimeError(f"no TF {C.BASE_FRAME} -> {C.GRASP_FRAME}")
        return tuple(tf[0])

    def to_base_frame(self, point, source_frame):
        """Convert a point (x, y, z) in source_frame (e.g. "map") to base_link."""
        if source_frame in ("", C.BASE_FRAME):
            return tuple(point)
        tf = self.io.lookup(C.BASE_FRAME, source_frame)
        if tf is None:
            raise RuntimeError(f"no TF {C.BASE_FRAME} -> {source_frame}")
        return tuple(G.transform_point(tf[0], tf[1], point))

    # ---------------------------------------------------- single motions
    # All blocking. Each returns True if the driver reported success.
    def set_lift(self, height_m):
        return self.io.move({C.LIFT: _clamp(height_m, C.LIFT_LIMITS)})

    def lower_lift_until_contact(self, height_m, effort=C.LIFT_CONTACT_EFFORT):
        """Lower the lift, stopping early if it presses on something (floor or object)."""
        ok = self.io.move({C.LIFT: _clamp(height_m, C.LIFT_LIMITS)}, efforts={C.LIFT: effort})
        # 2026-12-01: grasps closed ~1.6 cm above the aim with no warning. This shows whether the
        # lift stopped short (contact, tolerance) or reached its target and the TF is what's off.
        self._info(f"lift: wanted {height_m:.3f} m, reached {self.lift_height():.3f} m, "
                   f"grasp center z {self.grasp_center_in_base()[2]:.3f} m")
        return ok

    def set_arm(self, extension_m):
        return self.io.move({C.ARM: _clamp(extension_m, C.ARM_LIMITS)})

    def retract_arm(self):
        return self.set_arm(C.ARM_LIMITS[0])

    def wrist_grasp_pose(self):
        """Standard gripper: straight out. Dex wrist: pointing down."""
        return self.io.move(dict(C.WRIST_GRASP_POSE))

    def set_gripper(self, aperture):
        return self.io.move({C.GRIPPER_CMD: aperture})

    def open_gripper(self, width=None):
        """Open fully, or to `width` (m), clamped to what the gripper can do."""
        g = C.GRIPPER
        a = g["open"] if width is None else _clamp(width, (g["min_open"], g["max_open"]))
        return self.set_gripper(a)

    def close_gripper(self):
        return self.set_gripper(C.GRIPPER["closed"])

    def squeeze(self):
        """Close on whatever is between the fingers. Returns True if the driver said the
        close finished.

        Closing on an object never reaches the "closed" target, so the driver often ends the
        move with a timeout (error -4 after its 10 s default_goal_timeout) while the fingers
        hold the object fine. Picks 16 and 18 (2026-12-04) treated that as a failure and left
        the arm out on the floor holding the can. So a close that doesn't finish isn't an
        error: the grasp check (finger position, effort, wrist camera) decides.
        """
        ok = self.close_gripper()
        if not ok:
            self._info("gripper: the close didn't finish (normal when closing on an object)")
        return ok

    def set_head(self, pan=None, tilt=None):
        pose = {}
        if pan is not None:
            pose[C.HEAD_PAN] = pan
        if tilt is not None:
            pose[C.HEAD_TILT] = tilt
        return self.io.move(pose) if pose else True

    def rotate_base(self, angle_rad):
        """Turn in place (positive = counter-clockwise). Position mode only."""
        return self._move_base(C.BASE_ROTATE, angle_rad)

    def drive_base(self, distance_m):
        """Drive straight (negative = backward). Position mode only."""
        return self._move_base(C.BASE_TRANSLATE, distance_m)

    def _move_base(self, joint, amount):
        ok = self.io.move({joint: amount})
        if ok:
            self._base_moves.append((joint, amount))
        return ok

    def return_to_start(self):
        """Undo every base turn and drive since this object was made, last first.
        Retracts the arm before moving. Returns True if every undo move succeeded."""
        if not self._base_moves:
            return True
        self.travel_pose()
        self._info(f"returning to the start: undoing {len(self._base_moves)} base move(s)")
        ok = True
        for joint, amount in reversed(self._base_moves):
            ok = self.io.move({joint: -amount}) and ok
        self._base_moves = []
        return ok

    def reset_for_next_pick(self):
        """Between objects: forget the last pick and go to the starting pose (lift up, wrist
        straight, arm in) with an empty gripper.

        Returns False, and the caller stops, if the pose fails or the gripper may still hold
        something: the next pick would put it down on the floor before opening.
        """
        self.last_pick = {}
        self._target_width = None
        self._wrist_looked = self._wrist_found = False
        if self.may_hold:
            self._warn("reset: the gripper may still hold the last object; not picking another")
            return False
        if not (self.position_mode() and self.travel_pose()):
            self._warn("reset: couldn't get back to the starting pose")
            return False
        return True

    def stow(self):
        return self.io.stow()

    def travel_pose(self):
        """Arm in, lift at a safe height, wrist in grasp pose: before driving or reaching.

        Up and wrist straight first, arm in last: a run that ended with the wrist turned
        in over the tray (2026-12-04) hit the base when the next run retracted first.
        """
        if self.lift_height() < C.SAFE_LIFT and not self.set_lift(C.SAFE_LIFT):
            return False
        return (self.wrist_grasp_pose() and self.retract_arm()
                and self.set_lift(C.SAFE_LIFT))

    def carry_pose(self):
        """With the object in the gripper: bring it in as far as is safe and hold it there,
        ready to drop.

        Lift up to SAFE_LIFT (never down: the object would hit the floor), wrist in the grasp
        pose, arm fully in, then squeeze again (the gripper eases off while it holds a stall).
        In the grasp pose the gripper sits beside the base, not over it, so an object that
        slips falls to the floor and not onto the robot, and drop_in_tray and drop_in_bin both
        start from here.

        Unlike travel_pose, a failed step doesn't skip the rest: a lift that stops short still
        lets the arm come in. The one exception is that the arm only retracts with the wrist
        straight, because retracting with it turned in hits the base.
        Returns True if the lift, wrist and arm all got there.
        """
        lifted = self.lift_height() >= C.SAFE_LIFT or self.set_lift(C.SAFE_LIFT)
        straight = self.wrist_grasp_pose() or self._wrist_straight()
        retracted = straight and self.retract_arm()
        self.squeeze()
        if not straight:
            self._warn("carry: the wrist isn't straight, so the arm stays out (it would hit the base)")
        if not (lifted and retracted):
            self._warn(f"carry: lift {'ok' if lifted else 'FAILED'}, "
                       f"arm {'in' if retracted else 'NOT in'} (extension "
                       f"{self.arm_extension():.3f} m); gripper left closed")
        return lifted and straight and retracted

    def _wrist_straight(self, tolerance=0.15):
        """True if joint states say the wrist yaw is in the grasp pose (within tolerance rad)."""
        try:
            yaw = self.io.joint(C.WRIST_YAW)[0]
        except KeyError:
            return False
        return abs(yaw - C.WRIST_GRASP_POSE[C.WRIST_YAW]) <= tolerance

    # ------------------------------------------------------- grasp check
    def is_holding(self):
        """True if the fingers stopped early on something AND (if enabled) are squeezing."""
        pos, eff = self.gripper_finger()
        g = C.GRIPPER
        holding = G.is_holding_object(pos, g["empty_closed_finger"], g["holding_tolerance"],
                                      finger_effort=eff, min_effort=g["min_holding_effort"],
                                      sure_gap=g.get("sure_holding_gap"))
        self._info(f"grasp check: finger={pos:.3f} effort={eff:.1f} holding={holding}")
        self.last_pick["grasp_check"] = {"finger": pos, "effort": eff, "holding": holding}
        return holding

    def fingers_blocked(self):
        """Right after a close: True if the fingers stopped at least sure_holding_gap short of
        where they stop on nothing, so something rigid is between them."""
        pos, _ = self.gripper_finger()
        return G.fingers_stopped_short(pos, C.GRIPPER["empty_closed_finger"],
                                       C.GRIPPER.get("sure_holding_gap"))

    def _put_back_down(self, arm_ext, grasp_z):
        """The gripper may still hold the object (an unconfirmed grasp): reach out to where it
        was, lower it until it's back on the floor, let go there, and go back up.

        Opening at the carry height dropped a held can about 45 cm; it tipped over and rolled
        away, and every later attempt grabbed at empty floor (pick15, 2026-12-04).
        """
        self._info("pick: the gripper may still hold the object: putting it back down first")
        start_lift = self.lift_height()
        self.set_arm(arm_ext)
        # Grasp center back to the height it closed at, so the object's bottom meets the floor;
        # the contact threshold stops it early if it touches down sooner.
        self.lower_lift_until_contact(self._lift_for_grasp_z(grasp_z + C.PUT_DOWN_CLEARANCE))
        _open_for_release(self)
        self.io.sleep(C.GRASP_SETTLE_S)
        self.may_hold = False
        self.set_lift(start_lift)
        if self.grasp_mode == "side":
            self.retract_arm()   # a side grasp lowers with the arm in, then reaches around it

    # ---------------------------------------------------------- picking
    def check_object_reachable(self, obj_base):
        """Is the object beside the arm and within reach? (geometry.check_reach dict)"""
        grasp = self.grasp_center_in_base()
        return G.check_reach(obj_base, grasp, C.REACH_X_TOLERANCE,
                             max_side_distance=self._max_side_reach(),
                             min_side_distance=C.MIN_SIDE_DISTANCE)

    def _max_side_reach(self):
        """How much further out the gripper can still reach from where it is now (m)."""
        return C.ARM_LIMITS[1] - self.arm_extension()

    # ------------------------------------------------------- wrist camera
    def center_over_object(self, obj, passes=None):
        """Top grasp, gripper out over the object: re-aim at where the wrist camera sees it,
        looking again after each correction, up to `passes` times (default
        C.WRIST_CENTER_PASSES), until it's within C.WRIST_CENTER_TOLERANCE.

        Returns the aim point to use from now on (unchanged if the camera isn't running or
        doesn't see the object there).
        """
        passes = C.WRIST_CENTER_PASSES if passes is None else passes
        for n in range(1, passes + 1):
            obj, moved = self._center_once(obj, f" (pass {n}/{passes})" if passes > 1 else "")
            if not moved:
                break
        return obj

    def _center_once(self, obj, tag=""):
        """One wrist-camera look and correction. Returns (aim point, True if it moved)."""
        self.io.sleep(C.WRIST_SETTLE_S)
        seen = self.io.wrist_detections(C.WRIST_WAIT_S)
        if seen is None:
            self._info("wrist camera: not running (no images), keeping the head camera's estimate")
            return obj, False
        self._wrist_looked = True
        # A model detection first; a depth blob only if none matches and it's about the right size.
        model, blobs = G.split_wrist_detections(seen, self._target_width, C.WRIST_BLOB_SIZE_RATIO)
        match, source = G.nearest_xy(model, obj[:2], C.WRIST_MATCH_RADIUS), "model"
        if match is None:
            match, source = G.nearest_xy(blobs, obj[:2], C.WRIST_MATCH_RADIUS), "depth blob"
        self.last_pick["wrist_detections"] = len(seen)
        self.last_pick["wrist_matched"] = match is not None
        self._wrist_found = self._wrist_found or match is not None
        self.last_pick["wrist_source"] = source if match is not None else None
        counts = (f"{len(model)} model, {len(seen) - len(model)} depth blob "
                  f"({len(blobs)} the right size)")
        if match is None:
            if seen:
                near = min(seen, key=lambda p: math.dist(p[:2], obj[:2]))
                self._warn(f"wrist camera: {counts}, nearest "
                           f"{math.dist(near[:2], obj[:2]) * 100:.1f} cm from the aim at "
                           f"({near[0]:.3f}, {near[1]:.3f}) (match radius "
                           f"{C.WRIST_MATCH_RADIUS * 100:.0f} cm), keeping the estimate")
            else:
                self._warn("wrist camera: no detections under the gripper, keeping the estimate")
            return obj, False
        # Aim TF's grasp center so that the real fingertip midpoint lands on the object.
        target = (match[0] - C.GRASP_FORWARD, match[1] + C.GRASP_OUT, obj[2])
        offset = math.dist(target[:2], self.grasp_center_in_base()[:2])
        if offset < C.WRIST_CENTER_TOLERANCE:
            self._info(f"wrist camera: centered within {offset * 100:.1f} cm{tag} on a {source} "
                       f"detection [{counts}]")
            return target, False
        self._info(f"wrist camera: re-centering by {offset * 100:.1f} cm{tag} on a {source} "
                   f"detection [{counts}]")
        return self.correct_reach(target), True

    def correct_reach(self, obj):
        """Arm out: move the grasp center onto obj in the floor plane, from where TF says the
        gripper is now (a base nudge along x, the arm along y). Returns obj in the new base frame.

        The arm doesn't extend exactly along -y (measured: 2 cm forward drift at full reach),
        so a plan made with the arm retracted lands beside the object.
        """
        plan = G.plan_reach(obj, self.grasp_center_in_base(), self.arm_extension(),
                            self.lift_height(), arm_limits=C.ARM_LIMITS, lift_limits=C.LIFT_LIMITS)
        if abs(plan["drive_x"]) > C.REACH_CORRECTION_MIN:
            self._info(f"reach: nudging the base {plan['drive_x'] * 100:.1f} cm to line up")
            self.drive_base(plan["drive_x"])
            obj = tuple(G.point_after_base_translation(obj, plan["drive_x"]))
        if abs(plan["arm_ext"] - self.arm_extension()) > C.REACH_CORRECTION_MIN:
            self.set_arm(plan["arm_ext"])
        return obj

    def wrist_sees_it_held(self, obj, object_height):
        """After lifting: True if the wrist camera sees the object up in the gripper, False if
        it's still on the floor at obj, None if it can't tell (not seen, or camera not running).

        A held object is up by the camera, so it measures much taller than it did on the floor.
        Model detections only: a depth blob beside the held can (a reflection, a finger) measured
        6 cm and read as "still on the floor" (pick15, 2026-12-04).
        """
        self.io.sleep(C.WRIST_SETTLE_S)
        model, _ = G.split_wrist_detections(self.io.wrist_detections(C.WRIST_WAIT_S) or [])
        match = G.nearest_xy(model, obj[:2], C.WRIST_MATCH_RADIUS)
        if match is None:
            return None
        return match[3] > object_height + C.WRIST_LEFT_BEHIND_MARGIN

    def _lift_for_grasp_z(self, z):
        """Lift that puts the grasp center at height z, from where it is now (the gripper
        rises as the arm extends, so a lift planned with the arm in comes out high)."""
        return self.lift_height() + (z - self.grasp_center_in_base()[2])

    def align_base_to_object(self, obj_base):
        """Turn and drive so the object is beside the arm; returns its new base_link point.

        NAVIGATION owns the final approach, so picks only call this with
        align_base=True (for testing manipulation on its own).
        """
        obj = obj_base
        drive = G.approach_drive(obj[:2], self.grasp_center_in_base()[1],
                                 C.MIN_SIDE_DISTANCE, self._max_side_reach(),
                                 target_side=C.APPROACH_SIDE_DISTANCE)
        if drive:
            # Out of reach from here (too far, or too close): face it and drive first.
            face = math.atan2(obj[1], obj[0])
            self._info(f"align: facing the object ({math.degrees(face):.1f} deg), "
                       f"driving {drive:.3f} m")
            self.rotate_base(face)
            obj = G.point_after_base_translation(G.point_after_base_rotation(obj, face), drive)
            self.drive_base(drive)
        theta = G.base_rotation_to_put_object_on_arm_side(obj[:2])
        self._info(f"align: rotating base {math.degrees(theta):.1f} deg")
        self.rotate_base(theta)
        obj = G.point_after_base_rotation(obj, theta)
        dx = obj[0] - self.grasp_center_in_base()[0]
        if abs(dx) > 0.005:
            self.drive_base(dx)
            obj = G.point_after_base_translation(obj, dx)
        return tuple(obj)

    def approach(self, obj_base, measure, rounds=2):
        """Line up beside the object, then re-measure it from where the robot actually ended up
        and correct until it's reachable without moving the base again.

        Wheels slip (on carpet especially), so a position measured before a base move is off
        after it. measure() returns the object's current base_link point, or None if it can't.
        Returns (last known point, True if reachable from here with the arm alone).
        """
        self.align_base_to_object(obj_base)
        for _ in range(rounds):
            seen = measure()
            if seen is None:
                return obj_base, False
            obj_base = tuple(seen)
            reach = self.check_object_reachable(obj_base)
            self._info(f"approach: measured at ({obj_base[0]:.3f}, {obj_base[1]:.3f}) in base_link, "
                       f"dx={reach['dx']:.3f} side={reach['side_dist']:.3f}: "
                       f"{reach['reason'] or 'in reach'}")
            if reach["ok"]:
                return obj_base, True
            self.align_base_to_object(obj_base)
        return obj_base, False

    def pick_litter(self, litter, retries=C.DEFAULT_RETRIES, align_base=False):
        """Pick a clean_sweep_interfaces/LitterObject (use the one litter/refine returns).

        Uses its position (the object's center, any frame with TF to base_link, normally
        "map" or "odom"), width and height.
        """
        frame = litter.position.header.frame_id
        p = litter.position.point
        try:
            # Perception reports the object's center (z = half its height), but the pick
            # aims from the floor point: using the center aimed at the object's top.
            floor_base = self.to_base_frame((p.x, p.y, p.z - float(litter.height) / 2), frame)
        except RuntimeError as e:
            self._warn(f"pick: {e}")
            return {"result": self.ERROR, "attempts": 0, "reach": None, "message": str(e)}
        if C.AIM_FORWARD or C.AIM_OUT:
            # The arm side is -y, so "further out" is more negative y.
            self._info(f"pick: aim correction {C.AIM_FORWARD * 100:+.1f} cm forward, "
                       f"{C.AIM_OUT * 100:+.1f} cm out")
            floor_base = (floor_base[0] + C.AIM_FORWARD, floor_base[1] - C.AIM_OUT, floor_base[2])
        return self.pick_object_at(floor_base, object_width=float(litter.width),
                                   object_height=float(litter.height),
                                   retries=retries, align_base=align_base)

    def pick_object_at(self, floor_point_base, object_width=0.05, object_height=0.05,
                       retries=C.DEFAULT_RETRIES, align_base=False):
        """Pick an object whose center ON THE FLOOR is floor_point_base (base_link).

        Assumes navigation parked the robot with the object beside it on the arm side
        (-y), within reach; align_base=True lets this function turn/drive itself instead.

        Side grasp (standard gripper): open, lower to the grasp height, extend around
        the object, close. Top grasp (dex wrist): open, extend over it, lower until
        contact, close. Then lift, squeeze again and check the grasp (finger position and
        effort; catches slips), and bring the arm in to the carry pose (carry_pose) whatever
        the outcome: a failed move after closing must not leave the arm out holding the object.
        On a miss, retry.

        Returns {"result": <code>, "attempts": n, "reach": dict | None, "message": str}.
        """
        self.last_pick = {}
        self._target_width = object_width
        g = C.GRIPPER
        width = G.grasp_width(object_width, object_height, self.grasp_mode)
        if width > g["max_open"]:
            msg = f"object width {width:.3f} m > gripper max {g['max_open']:.3f} m"
            self._warn(f"pick: {msg}, skipping")
            return {"result": self.TOO_LARGE, "attempts": 0, "reach": None, "message": msg}

        if not self.position_mode() or not self.travel_pose():
            return {"result": self.ERROR, "attempts": 0, "reach": None,
                    "message": "could not prepare Stretch for pickup"}

        target_z = G.grasp_height(floor_point_base[2], object_height, C.GRASP_HEIGHT_FRACTION,
                                  C.GRASP_MIN_HEIGHT, C.GRASP_Z_OFFSET)
        obj = (floor_point_base[0], floor_point_base[1], target_z)
        if align_base:
            obj = self.align_base_to_object(obj)

        reach = self.check_object_reachable(obj)
        if not reach["ok"]:
            self._warn(f"pick: cannot reach: {reach['reason']} "
                       f"(dx={reach['dx']:.3f}, side={reach['side_dist']:.3f})")
            return {"result": self.NEEDS_REPOSITION, "attempts": 0, "reach": reach,
                    "message": reach["reason"]}

        attempts = retries + 1
        for attempt in range(1, attempts + 1):
            plan = G.plan_reach(obj, self.grasp_center_in_base(), self.arm_extension(),
                                self.lift_height(), z_offset=0.0,
                                arm_limits=C.ARM_LIMITS, lift_limits=C.LIFT_LIMITS)
            self._info(f"pick attempt {attempt}/{attempts} ({self.grasp_mode}): {plan}")
            if plan["clamped"]:
                self._warn("pick: a joint limit was hit; the grasp may miss")
            if self.may_hold:
                self._put_back_down(plan["arm_ext"], obj[2])
            self._wrist_looked = self._wrist_found = False

            # Fully open: gripper_aperture isn't metres on the real robot, so opening "to the
            # object's width" left the fingers partway closed. They close until contact anyway.
            if self.grasp_mode == "side":
                self.open_gripper()
                # Lower beside the object (arm still in), then reach around it.
                self.lower_lift_until_contact(plan["lift"])
                self.set_arm(plan["arm_ext"])
            else:
                # Reach over the object, line up with the wrist camera, then come down onto it.
                # Open only once out there: on a retry after an unconfirmed grasp the object may
                # still be in the gripper, and it should fall back where it was, not by the base.
                self.set_arm(plan["arm_ext"])
                self.open_gripper()
                obj = self.correct_reach(obj)
                obj = self.center_over_object(obj)
                # Come down to just above the object and center again: from there the wrist
                # camera is close and accurate, and off-center fingers push it over on closing.
                top = floor_point_base[2] + object_height
                self.lower_lift_until_contact(self._lift_for_grasp_z(top + C.PRE_GRASP_CLEARANCE))
                obj = self.center_over_object(obj)
                if self._wrist_looked and not self._wrist_found:
                    # The camera was running and looked from high up and from close, and the
                    # object wasn't under the gripper either time. Closing would grab empty floor
                    # at a stale estimate: pick15's later attempts and pick12's second did, after
                    # the can had been dropped or knocked away (2026-12-04). Back off instead; the
                    # caller re-measures. (Refine failing alone doesn't mean it's gone: pick24's
                    # refine failed and the wrist camera found the can and grabbed it.)
                    msg = "the wrist camera never saw the object under the gripper: not closing"
                    self._warn(f"pick: {msg}")
                    self.carry_pose()
                    return {"result": self.NOT_FOUND, "attempts": attempt, "reach": reach,
                            "message": msg}
                self.lower_lift_until_contact(self._lift_for_grasp_z(obj[2]))

            # Close, lift, squeeze again, then check once: a weak grasp slips while lifting.
            # The gripper's stall protection backs the motor off while it squeezes (the springy
            # fingers keep holding), so a reading before the lift, or without the second
            # squeeze, can look empty while holding. Checking before the lift too made the
            # pick drop objects it had lifted fine.
            g_now = self.grasp_center_in_base()
            self.last_pick["closing"] = {"gripper": g_now, "aim": obj, "attempt": attempt}
            self._info("pick: closing with the gripper at ({:.3f}, {:.3f}, {:.3f}), aim ({:.3f}, "
                       "{:.3f}, {:.3f}) in base_link".format(*g_now, *obj))
            # From here the gripper may hold the object, so every way out goes through
            # carry_pose: a failed move must not leave the arm out on the floor.
            self.may_hold = True
            self.squeeze()
            self.io.sleep(C.GRASP_SETTLE_S)
            self.set_lift(C.SAFE_LIFT)   # if it stops short, carry_pose tries again
            self.squeeze()
            self.io.sleep(C.GRASP_SETTLE_S)
            wrist = self.wrist_sees_it_held(obj, object_height) if self.grasp_mode == "top" else None
            if wrist is False:
                self._warn("wrist camera: the object is still on the floor")
            elif wrist:
                # Soft things (paper) barely load the fingers, so trust the camera over effort.
                self._info("wrist camera: the object is in the gripper")
            finger_holding = self.is_holding()
            # Fingers stopped well short of closed: something rigid is in the gripper, whatever
            # the camera says. The camera only confirms what the fingers can't feel (paper), or
            # settles an ambiguous reading. Pick15 (2026-12-04): the can was in the gripper and
            # the fingers said so (-0.070, empty -0.084), but a junk wrist detection next to it
            # read as "still on the floor", the retry opened the gripper, and the can was lost.
            blocked = self.fingers_blocked()
            if blocked and wrist is False:
                self._warn("pick: the wrist camera says it's still on the floor, but the fingers "
                           "stopped well short of closed on something: trusting the fingers")
            held = blocked or wrist or (wrist is None and finger_holding)
            # Checked first (the wrist camera has to look while the arm is still out), then
            # bring it in: lift up, wrist straight, arm in, squeeze.
            if not self.carry_pose():
                return {"result": self.ERROR, "attempts": attempt, "reach": reach,
                        "message": "could not bring the arm all the way in; gripper left closed"}
            if held:
                return {"result": self.SUCCESS, "attempts": attempt, "reach": reach, "message": ""}
            if wrist is None or finger_holding:
                msg = "pickup could not be verified; gripper left closed for inspection"
                self._warn(f"pick: {msg}")
                return {"result": self.GRASP_UNCERTAIN, "attempts": attempt, "reach": reach,
                        "message": msg}

            # Both checks indicate a miss. Only the next attempt may reopen the gripper.
            self.may_hold = False
            self._warn(f"pick: grasp attempt {attempt} failed")

        return {"result": self.GRASP_FAILED, "attempts": attempts, "reach": reach,
                "message": "grasp failed on every attempt"}

    # ---------------------------------------------------------- dropping
    def drop_in_bin(self, lift=C.BIN_DROP_LIFT, arm=C.BIN_DROP_ARM, backup=C.BIN_DROP_BACKUP):
        """Bin on the arm side: drive `backup` m backward, raise above the rim,
        reach over, open, come back, then confirm the gripper is empty.

        Require evidence of a payload immediately before opening and an empty
        gripper afterward. Returns False if either check or a motion fails.
        """
        if not self.position_mode() or (backup > 0 and not self.drive_base(-backup)):
            return False
        if not (self.set_lift(lift) and self.set_arm(arm)):
            self.retract_arm()
            return False
        self.squeeze()
        self.io.sleep(C.GRASP_SETTLE_S)
        if not self.is_holding():
            self._warn("drop: no payload confirmed; gripper left closed")
            if self.retract_arm():
                self.set_lift(C.SAFE_LIFT)
            return False

        _open_for_release(self)
        self.io.sleep(C.GRASP_SETTLE_S)
        if not self.retract_arm():
            return False
        self.squeeze()
        self.io.sleep(C.GRASP_SETTLE_S)
        released = not self.is_holding()
        self.may_hold = not released
        if not released:
            self._warn("drop: object still in the gripper (did not fall out)")
        restored_lift = self.set_lift(C.SAFE_LIFT)
        return released and restored_lift

    def drop_in_tray(self, yaw=None, lift=None, pitch=None):
        """Drop the held object into the tray on the robot's base.

        Arm fully in, wrist turned toward the mast and tilted up a little (dex wrist) so the
        fingertips swing in over the tray, all while still high (nothing to hit up there),
        then lower until the object touches the tray or `lift` is reached, open,
        and go back up. No "still holding?" check before opening: the pick confirmed it.
        Whatever happens, it ends up high with the wrist straight again, so the next
        move doesn't drag a turned-in wrist into the base.
        Returns True if the gripper is empty afterward.
        """
        yaw = C.TRAY_DROP_YAW if yaw is None else yaw
        lift = C.TRAY_DROP_LIFT if lift is None else lift
        pitch = C.TRAY_DROP_PITCH if pitch is None else pitch
        if not self.position_mode() or not self.retract_arm():
            return False
        if self.lift_height() < C.SAFE_LIFT and not self.set_lift(C.SAFE_LIFT):
            return False
        try:
            # Squeeze again first: the gripper eases off while holding a stall (e.g. while
            # waiting at the prompt), and it visibly loosened before the turn (2026-12-04).
            self.squeeze()
            if not self.io.move({C.WRIST_YAW: yaw}):
                return False
            if C.HAS_DEX_WRIST and not self.io.move({C.WRIST_PITCH: pitch}):
                return False
            self.squeeze()
            self.lower_lift_until_contact(lift)   # stops above the tray; contact only as a safety
            _open_for_release(self)
            self.io.sleep(C.GRASP_SETTLE_S)
        finally:
            restored = self.set_lift(C.SAFE_LIFT) and self.wrist_grasp_pose()
        if not restored:
            return False
        self.squeeze()
        self.io.sleep(C.GRASP_SETTLE_S)
        released = not self.is_holding()
        self.may_hold = not released
        if not released:
            self._warn("tray drop: object still in the gripper (did not fall out)")
        return released


def _open_for_release(robot):
    """Open to let go. The real gripper's "open" (0.30) is past where the driver stops, so the
    move can time out (pick16, pick19) with the fingers open. Opening isn't gated on that:
    the caller closes again afterward and checks the gripper is empty."""
    if not robot.open_gripper():
        robot._info("gripper: the open didn't finish; the empty check afterward decides")


def _clamp(v, limits):
    return min(max(v, limits[0]), limits[1])

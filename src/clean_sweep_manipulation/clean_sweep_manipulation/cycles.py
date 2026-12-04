"""Pick, drop in the tray, reset, repeat: the loop behind `demo_pick -p count:=N`.

No ROS imports, so it is unit-tested (test/test_cycles.py). demo_pick passes in how to find
an object, pick it and tell perception how it went.
"""


class NoMoreLitter(Exception):
    """find() looked and found nothing to pick: the loop ends normally."""


# Tracker states a cycle reports through mark(); demo_pick maps them to LitterObject.STATE_*.
PICKED = "picked"    # off the floor (in the tray or the gripper): never target it again
FAILED = "failed"    # every try missed: skip it from now on instead of retrying forever

ASK_UNCERTAIN = "Grasp not confirmed. Is the object in the gripper? Drop it in the tray? [y/N] "
ASK_DROP = "Drop it in the tray? [y/N] "


def _yes(ask, question):
    return ask(question).strip().lower() == "y"


def run_cycles(robot, find, pick, mark, count=1, auto_tray=False, ask=input,
               return_to_start=True, say=print):
    """Up to `count` times: find the nearest object, pick it, drop it in the tray, go back to
    where the robot started and reset for the next one.

    find()          -> target, or raises NoMoreLitter
    pick(target)    -> a pick result dict ({"result": code, "attempts": n, "message": str, ...})
    mark(target, s) -> tell the tracker it was PICKED or FAILED (FAILED: next scan skips it)
    auto_tray       -> drop a confirmed grasp without asking (asked anyway if it's unconfirmed)

    Stops early, gripper never left holding something while it reaches again, when:
    nothing is left; a pick errors; a held object isn't dropped (declined or fell short);
    the reset fails. Returns (pick results in order, why it stopped, True if that was a
    normal end rather than a problem someone has to look at).
    """
    results = []
    for n in range(1, count + 1):
        tag = f"[object {n}/{count}] " if count > 1 else ""
        try:
            target = find()
        except NoMoreLitter as e:
            return results, f"no more litter: {e}", True
        out = pick(target)
        results.append(out)
        code = out["result"]
        say(f"{tag}RESULT: {code} after {out['attempts']} attempt(s). {out['message']}")

        if code == robot.ERROR:
            return results, f"pick error: {out['message']}", False
        if code == robot.NEEDS_REPOSITION and out.get("reach"):
            say(f"  drive the base by dx={out['reach']['dx']:.3f} m")

        stop = None
        if code in (robot.SUCCESS, robot.GRASP_UNCERTAIN):
            sure = code == robot.SUCCESS
            if (sure and auto_tray) or _yes(ask, ASK_DROP if sure else ASK_UNCERTAIN):
                released = robot.drop_in_tray()
                say(f"{tag}released in the tray: {released}")
                if not released:
                    mark(target, PICKED)   # it's off the floor either way
                    return results, "the object is still in the gripper after the tray drop", False
            elif code == robot.GRASP_UNCERTAIN:
                return results, out["message"], False   # gripper still closed: someone has to look
            else:
                stop = "kept the object in the gripper (no tray drop)"
            mark(target, PICKED)
        else:
            mark(target, FAILED)

        if return_to_start:
            say(f"{tag}back at the start: {robot.return_to_start()}")
        if stop:
            return results, stop, True
        if n < count and not robot.reset_for_next_pick():
            return results, "couldn't reset for the next object (see the warnings above)", False
    return results, (f"done: {count} object(s)" if count > 1 else "done"), True

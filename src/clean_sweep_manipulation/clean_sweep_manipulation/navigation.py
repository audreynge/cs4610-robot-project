"""Plan side-on approaches and execute them through Nav2."""

import math


def approach_pose(target, base, standoff, arm_x):
    """Return (x, y, yaw) so the target is at (arm_x, -standoff) in base_link."""
    heading = math.atan2(target[1] - base[1], target[0] - base[0])
    yaw = heading + math.pi / 2
    return (
        target[0] - arm_x * math.cos(yaw) - standoff * math.sin(yaw),
        target[1] - arm_x * math.sin(yaw) + standoff * math.cos(yaw),
        math.atan2(math.sin(yaw), math.cos(yaw)),
    )


class Navigator:
    def __init__(self, robot, action_name, timeout):
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient

        self.robot = robot
        self.action = NavigateToPose
        self.client = ActionClient(robot.node, NavigateToPose, action_name)
        self.timeout = timeout
        if not self.client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"Nav2 action {action_name} is unavailable")

    def go(self, pose):
        from action_msgs.msg import GoalStatus
        from clean_sweep_manipulation.robot_io import _wait

        goal = self.action.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.robot.node.get_clock().now().to_msg()
        x, y, yaw = pose
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)

        pending = None
        try:
            if not self.robot.navigation_mode():
                raise RuntimeError("Stretch refused navigation mode")
            pending = self.client.send_goal_async(goal)
            handle = _wait(pending, 10.0)
            if handle is None or not handle.accepted:
                raise RuntimeError("Nav2 goal acknowledgement timed out" if handle is None
                                   else "Nav2 rejected the goal")
            result = _wait(handle.get_result_async(), self.timeout)
            if result is None:
                raise RuntimeError(f"Nav2 goal timed out after {self.timeout:g} s")
            pending = None  # terminal result, so no cancellation is needed
            if result.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"Nav2 stopped with action status {result.status}")
        finally:
            try:
                if pending is not None:
                    if pending.done():
                        cancellation = self._cancel(pending)
                        if cancellation is not None:
                            _wait(cancellation, 3.0)
                            _wait(pending.result().get_result_async(), 5.0)
                    else:
                        pending.add_done_callback(self._cancel)
            finally:
                if not self.robot.position_mode():
                    raise RuntimeError("Could not restore Stretch position mode")

    def _cancel(self, pending):
        handle = pending.result()
        if handle is None or not handle.accepted:
            return
        # This callback can also run on the executor when acknowledgement is late.
        return handle.cancel_goal_async()

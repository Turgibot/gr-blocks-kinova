"""SimGrArm: the arm in Gazebo (gr_blocks.launch.py with "mode": "sim").

What is Gazebo-specific: the gripper table measured in the sim, a gripper move sent as a stream of waypoints, the grasp
held by a weld (one DetachableJoint per cube, "weld": true in gr_blocks.json), and cubes reset by teleporting them.
"""
import math
import subprocess
import time

from control_msgs.action import ParallelGripperCommand
from gz.msgs10.empty_pb2 import Empty
from gz.transport13 import Node as GzNode

from gr_blocks_ros.arm.gr_arm import GrArm, MoveHandle
from gr_blocks_ros.arm.gripper import MODEL_TABLE

WORLD = "blocks_world"  # Gazebo world name
CLOSE_MARGIN_MM = 7.0  # gripper opening when closed on a cube: the cube width + this (the weld holds the cube, not the fingers)
CLOSE_DURATION = 1.0  # s, closing the gripper on the cube
# The sim's finger_joint jams at its 0.7 rad limit: closed that far (or close enough to overshoot to it, 0.66 and 0.68
# did) it stays at 0.700 under every later open command until an arm move shakes it free, while the gripper handles
# report success (measured 2026-11-30, see the commit that added MAX_ANGLE). The start-up's "close" (needed on
# the real arm, folded at Retract) then left the sim's gripper closed for the first moves. Commands are capped here; at
# 0.6 rad (23 mm) it overshot to 0.655 at most and opened every time. Grasps close to about 0.5 rad.
MAX_ANGLE = 0.6  # rad


class SimGrArm(GrArm):
    GRIPPER_TABLE = MODEL_TABLE  # Gazebo's finger_joint is the URDF joint itself

    def __init__(self, cube_ids, base_z, cube_mm=45.0, **kwargs):
        """cube_ids: the cubes (models block_<id> of the generated world, each with a DetachableJoint, gr_blocks.launch.py).
        base_z: m, height of base_link in the Gazebo world (geometry.Geometry base_z_world, where the launch spawns it).
        cube_mm: the cubes' width ("cube.size")."""
        super().__init__(**kwargs)
        self._base_z = base_z
        self._close_mm = cube_mm + CLOSE_MARGIN_MM  # 52 mm for the 45 mm cubes
        self._gz = GzNode()  # the attach / detach topics of the cubes' DetachableJoint plugins
        self._attach_pub = {cube_id: self._gz.advertise(f"/gr_blocks/attach/{cube_id}", Empty) for cube_id in cube_ids}
        self._detach_pub = {cube_id: self._gz.advertise(f"/gr_blocks/detach/{cube_id}", Empty) for cube_id in cube_ids}

    # ---- gripper ----
    def move_gripper_angle(self, angle, duration=1.0):
        """Start moving finger_joint to `angle` (rad) in `duration` seconds; returns a MoveHandle.

        The gripper action has no duration, so a timer sends a waypoint every 0.1 s (a straight line in angle from the
        current finger_joint position); the handle finishes when the last waypoint is reached (about `duration` s).
        """
        if duration <= 0:
            raise ValueError(f"duration must be > 0, got {duration}")
        angle = min(angle, MAX_ANGLE)  # see MAX_ANGLE
        if not self._gripper.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("no /robotiq_gripper_controller/gripper_cmd: is the sim running in this ROS_DOMAIN_ID?")
        deadline = time.monotonic() + 5.0
        while "finger_joint" not in self._joints:  # filled by the executor thread
            if time.monotonic() > deadline:
                raise RuntimeError("no finger_joint in /joint_states")
            time.sleep(0.05)
        start = self._joints["finger_joint"]
        steps = max(1, round(duration / 0.1))
        handle = MoveHandle()
        state = {"k": 0, "goal": None}

        def on_result(fut):
            handle._finish()

        def on_response(fut):
            state["goal"] = fut.result()
            if not state["goal"].accepted:
                handle._finish("gripper goal rejected")
            elif state["k"] == steps:  # the last waypoint: finished when it is reached
                state["goal"].get_result_async().add_done_callback(on_result)

        def tick():
            if handle.done():
                timer.cancel()
                return
            state["k"] += 1
            goal = ParallelGripperCommand.Goal()
            goal.command.name = ["finger_joint"]
            goal.command.position = [float(start + (angle - start) * state["k"] / steps)]
            self._gripper.send_goal_async(goal).add_done_callback(on_response)
            if state["k"] == steps:
                timer.cancel()

        def cancel():
            timer.cancel()
            if state["goal"] is not None:
                state["goal"].cancel_goal_async()

        timer = self.create_timer(duration / steps, tick)
        handle._cancel_fn = cancel
        return handle

    # ---- holding a cube: close, then weld; unweld, then open ----
    def _grasp(self, cube_id):
        """Close to the cube width + CLOSE_MARGIN_MM, then weld the cube to the gripper at its current relative pose (the fingers alone do not
        hold a cube in Gazebo, docs/PHASE3_NOTES.md)."""
        self.move_gripper_dist(self._close_mm, CLOSE_DURATION).wait()
        self._attach_pub[cube_id].publish(Empty())

    def _release(self, cube_id, open_mm, duration):
        """Undo the weld (the cube rests under physics again), then open the gripper."""
        self._detach_pub[cube_id].publish(Empty())
        self.move_gripper_dist(open_mm, duration).wait()

    # ---- the cubes and the robot ----
    def reset_cubes(self, cubes):
        """Teleport every cube to its place (Gazebo set_pose), whether or not it was moved.

        Needs the sim in the same GZ_PARTITION as this process (the usual exports).
        """
        for cube_id, (x, y, z, yaw) in cubes:
            request = (f'name: "block_{cube_id}" position: {{x: {x} y: {y} z: {z + self._base_z}}} '
                       f'orientation: {{x: 0 y: 0 z: {math.sin(yaw / 2)} w: {math.cos(yaw / 2)}}}')
            try:
                result = subprocess.run(
                    ["gz", "service", "-s", f"/world/{WORLD}/set_pose", "--reqtype", "gz.msgs.Pose",
                     "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", request],
                    capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"gz service set_pose for block_{cube_id} did not finish within 10 s") from None
            if "true" not in result.stdout:
                raise RuntimeError(f"could not teleport block_{cube_id}: {result.stdout.strip() or result.stderr.strip()}")

    def recover(self):
        """Nothing to do: the simulated arm has no faults."""

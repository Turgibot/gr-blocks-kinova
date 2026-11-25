"""SimGrArm: the arm in Gazebo (gr_blocks.launch.py with "mode": "sim").

What is Gazebo-specific: the gripper table measured in the sim, a gripper move sent as a stream of waypoints, the grasp
held by a weld (one DetachableJoint per cube, "weld": true in gr_blocks.json), and cubes reset by teleporting them.
"""
import subprocess
import time

from control_msgs.action import ParallelGripperCommand
from gz.msgs10.empty_pb2 import Empty
from gz.transport13 import Node as GzNode

from gr_blocks_ros.gr_arm import GrArm, MoveHandle

# finger_joint [rad] -> gap between the finger pad frames [mm], measured in the sim (docs/PHASE2_NOTES.md, gripper_gap)
_ANGLE = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7)
_FRAME_GAP_MM = (134.2, 105.4, 69.1, 50.0, 30.4, 10.6)
_PAD_THICKNESS_MM = 7.5  # pad collision box along its normal (URDF); contact-surface gap = frame gap - this

LETTERS = "ABEFHLMORSTW"  # the cubes: models block_<letter> in the world, each with a DetachableJoint (gr_blocks.launch.py)
WORLD = "blocks_world"  # Gazebo world name
BASE_Z = 0.358  # m, height of base_link in the Gazebo world: table top 0.30 + the 5.8 cm riser (gr_blocks.launch.py spawn z)
CLOSE_MM = 52.0  # gripper opening when closed on a cube (the weld holds the cube, not the fingers)
CLOSE_DURATION = 1.0  # s, closing the gripper on the cube


class SimGrArm(GrArm):
    GRIPPER_TABLE = (_ANGLE, tuple(g - _PAD_THICKNESS_MM for g in _FRAME_GAP_MM))

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._gz = GzNode()  # the attach / detach topics of the cubes' DetachableJoint plugins
        self._attach_pub = {letter: self._gz.advertise(f"/gr_blocks/attach/{letter}", Empty) for letter in LETTERS}
        self._detach_pub = {letter: self._gz.advertise(f"/gr_blocks/detach/{letter}", Empty) for letter in LETTERS}

    # ---- gripper ----
    def move_gripper_angle(self, angle, duration=1.0):
        """Start moving finger_joint to `angle` (rad) in `duration` seconds; returns a MoveHandle.

        The gripper action has no duration, so a timer sends a waypoint every 0.1 s (a straight line in angle from the
        current finger_joint position); the handle finishes when the last waypoint is reached (about `duration` s).
        """
        if duration <= 0:
            raise ValueError(f"duration must be > 0, got {duration}")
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
    def _grasp(self, letter):
        """Close to CLOSE_MM, then weld the cube to the gripper at its current relative pose (the fingers alone do not
        hold a cube in Gazebo, docs/PHASE3_NOTES.md)."""
        self.move_gripper_dist(CLOSE_MM, CLOSE_DURATION).wait()
        self._attach_pub[letter].publish(Empty())

    def _release(self, letter, open_mm, duration):
        """Undo the weld (the cube rests under physics again), then open the gripper."""
        self._detach_pub[letter].publish(Empty())
        self.move_gripper_dist(open_mm, duration).wait()

    # ---- the cubes and the robot ----
    def reset_cubes(self, cubes):
        """Teleport every cube to its place (Gazebo set_pose), whether or not it was moved.

        Needs the sim in the same GZ_PARTITION as this process (the usual exports).
        """
        for letter, (x, y, z) in cubes:
            request = (f'name: "block_{letter}" position: {{x: {x} y: {y} z: {z + BASE_Z}}} '
                       'orientation: {x: 0 y: 0 z: 0 w: 1}')
            try:
                result = subprocess.run(
                    ["gz", "service", "-s", f"/world/{WORLD}/set_pose", "--reqtype", "gz.msgs.Pose",
                     "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", request],
                    capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"gz service set_pose for block_{letter} did not finish within 10 s") from None
            if "true" not in result.stdout:
                raise RuntimeError(f"could not teleport block_{letter}: {result.stdout.strip() or result.stderr.strip()}")

    def recover(self):
        """Nothing to do: the simulated arm has no faults."""

"""RealGrArm: the real Gen3 + Robotiq 2F-140 through the Kortex driver (gr_blocks.launch.py with "mode": "real"), or the
driver's fake hardware ("use_fake_hardware": true).

What differs from the sim: no weld, so the fingers alone hold the cube (close below the cube width and let them stall on
it, then check the gap); one gripper goal per move (the Robotiq's speed is the driver's gripper_max_velocity); the cubes
are reset by hand; a Kinova fault is cleared through fault_controller.
"""
import math
import time

from control_msgs.action import ParallelGripperCommand
from example_interfaces.srv import Trigger

from gr_blocks_ros.arm.gr_arm import GrArm, MoveHandle
from gr_blocks_ros.arm.gripper import DRIVER_TABLE, MODEL_TABLE, angle_to_mm

SQUEEZE_MM = 15.0  # grasp: command the gap this far below the cube width, so the fingers stall on the cube
GRASP_TOLERANCE_MM = 8.0  # grasp check: the gap after closing must be within this of the cube width (wide while DRIVER_TABLE is not measured)
GRIPPER_TIMEOUT = 10.0  # s, longest wait for a gripper move


class RealGrArm(GrArm):
    GRIPPER_TABLE = DRIVER_TABLE  # commands go to the driver, in its units (gripper.py)

    def __init__(self, fake=False, cube_mm=45.0, labels=None, **kwargs):
        """fake: the driver runs Kortex's fake hardware ("use_fake_hardware" in gr_blocks.json): the fingers close to the
        commanded gap with nothing in between, so the grasp is not checked, and there are no faults to clear.
        cube_mm: the cubes' width ("cube.size"). labels: {cube id: the symbol on its front}, for the reset instructions."""
        super().__init__(**kwargs)
        self._fake = bool(fake)
        self._cube_mm = float(cube_mm)
        self._labels = dict(labels or {})
        self._reset_fault = self.create_client(Trigger, "/fault_controller/reset_fault")

    # ---- gripper ----
    def move_gripper_angle(self, angle, duration=1.0):
        """Start moving finger_joint to `angle` (rad); returns a MoveHandle that finishes when the gripper reports the goal
        reached or the fingers stalled (on a cube). One goal: the Robotiq moves at gripper_max_velocity (gr_blocks.json),
        so `duration` is not the time of the move (kept for the same call as the sim); the handle fails after
        GRIPPER_TIMEOUT s."""
        if not self._gripper.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("no /robotiq_gripper_controller/gripper_cmd: is gr_blocks.launch.py running in this ROS_DOMAIN_ID?")
        handle = MoveHandle()
        goal = ParallelGripperCommand.Goal()
        goal.command.name = ["finger_joint"]
        goal.command.position = [float(angle)]

        def on_result(fut):
            handle._finish()

        def on_response(fut):
            gh = fut.result()
            if not gh.accepted:
                handle._finish("gripper goal rejected")
                return
            handle._cancel_fn = gh.cancel_goal_async
            gh.get_result_async().add_done_callback(on_result)

        def on_timeout():
            timer.cancel()
            if not handle.done():
                if handle._cancel_fn is not None:
                    handle._cancel_fn()
                handle._finish(f"gripper did not finish within {GRIPPER_TIMEOUT:.0f} s")

        timer = self.create_timer(GRIPPER_TIMEOUT, on_timeout)
        handle._add_done_callback(timer.cancel)
        self._gripper.send_goal_async(goal).add_done_callback(on_response)
        return handle

    def gripper_mm(self):
        """The current gap between the fingers' contact surfaces [mm], from /joint_states. finger_joint there is in model
        units (finger_joint_relay translates the driver's value), so it is read with MODEL_TABLE."""
        deadline = time.monotonic() + 5.0
        while "finger_joint" not in self._joints:  # filled by the executor thread
            if time.monotonic() > deadline:
                raise RuntimeError("no finger_joint in /joint_states")
            time.sleep(0.05)
        return angle_to_mm(self._joints["finger_joint"], MODEL_TABLE)

    # ---- holding a cube: the fingers alone ----
    def _grasp(self, cube_id):
        """Close to SQUEEZE_MM below the cube width (the fingers stall on the cube at the driver's gripper_max_force), then
        check that the gap is the cube width: a smaller gap means the fingers closed on nothing (raises RuntimeError)."""
        self.move_gripper_dist(self._cube_mm - SQUEEZE_MM).wait(GRIPPER_TIMEOUT + 1.0)
        if self._fake:
            return
        time.sleep(0.2)  # the last /joint_states after the stall
        gap = self.gripper_mm()
        if abs(gap - self._cube_mm) > GRASP_TOLERANCE_MM:
            raise RuntimeError(f"grasp of cube {cube_id} missed: the fingers are {gap:.0f} mm apart, the cube is {self._cube_mm:.0f} mm")

    def _release(self, cube_id, open_mm, duration):
        """Open to `open_mm`; the cube stays where it was put."""
        self.move_gripper_dist(open_mm, duration).wait(GRIPPER_TIMEOUT + 1.0)

    # ---- the cubes and the robot ----
    def reset_cubes(self, cubes):
        """By hand: print where each cube goes (towers bottom to top, by their place in base_link; a cube's symbol after
        its id when they differ; its yaw when it is not 0) and wait for Enter."""
        towers = {}
        for cube_id, (x, y, z, yaw) in cubes:
            towers.setdefault((round(x, 3), round(y, 3)), []).append((z, cube_id, yaw))

        def name(cube_id, yaw):
            label = self._labels.get(cube_id, cube_id)
            turned = f" turned {math.degrees(yaw):+.0f} deg" if abs(yaw) > 1e-6 else ""
            return (cube_id if label == cube_id else f"{cube_id} ({label})") + turned

        print("Rebuild the starting towers by hand (bottom to top), robot's view, left (+y) to right:")
        for (x, y), stack in sorted(towers.items(), key=lambda item: -item[0][1]):
            print(f"  x = {x:.3f} m, y = {y:+.3f} m: {', '.join(name(c, w) for _, c, w in sorted(stack))}")
        try:
            input("Press Enter when the towers stand ... ")
        except EOFError:
            raise RuntimeError("no confirmation that the cubes were reset (end of input)") from None

    def recover(self):
        """Clear a Kinova fault (e.g. a protective stop after a collision) through fault_controller's reset_fault service.
        Nothing to do on fake hardware. Raises RuntimeError if the reset fails."""
        if self._fake:
            return
        if not self._reset_fault.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("no /fault_controller/reset_fault: is fault_controller running (gr_blocks.launch.py, mode real)?")
        future = self._reset_fault.call_async(Trigger.Request())
        deadline = time.monotonic() + 5.0
        while not future.done():
            if time.monotonic() > deadline:
                raise RuntimeError("/fault_controller/reset_fault did not answer")
            time.sleep(0.05)
        if not future.result().success:
            raise RuntimeError(f"fault reset failed: {future.result().message}")

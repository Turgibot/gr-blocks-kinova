"""RealGrArm: the real Gen3 + Robotiq 2F-140 through the Kortex driver (gr_blocks.launch.py with "mode": "real"), or the
driver's fake hardware ("use_fake_hardware": true).

What differs from the sim: no weld, so the fingers alone hold the cube (close below the cube width and let them stall on
it, then check the gap); one gripper goal per move (the Robotiq's speed is the driver's gripper_max_velocity); the cubes
are reset by hand; a Kinova fault is cleared through fault_controller.
"""
import time

import numpy as np
from control_msgs.action import ParallelGripperCommand
from example_interfaces.srv import Trigger

from gr_blocks_ros.gr_arm import GrArm, MoveHandle

# finger_joint [rad] <-> gap between the fingers' contact surfaces [mm].
# NOT MEASURED: a nominal straight line. The Kortex driver sends the Robotiq position as finger_joint / 0.81 * 100 %
# (kortex_driver hardware_interface.cpp, written for the 2F-85), and the 2F-140 opens 140 mm at 0 % and closes at 100 %.
# Replace with measured (angle, gap) pairs from the real gripper; keep the angles rising.
_ANGLE = (0.0, 0.81)
_GAP_MM = (140.0, 0.0)

CUBE_MM = 45.0  # cube width (experiment.CUBE_SIZE)
SQUEEZE_MM = 15.0  # grasp: command the gap this far below the cube width, so the fingers stall on the cube
GRASP_TOLERANCE_MM = 8.0  # grasp check: the gap after closing must be within this of CUBE_MM (wide while _GAP_MM is not measured)
GRIPPER_TIMEOUT = 10.0  # s, longest wait for a gripper move


class RealGrArm(GrArm):
    GRIPPER_TABLE = (_ANGLE, _GAP_MM)

    def __init__(self, fake=False, **kwargs):
        """fake: the driver runs Kortex's fake hardware ("use_fake_hardware" in gr_blocks.json): the fingers close to the
        commanded gap with nothing in between, so the grasp is not checked, and there are no faults to clear."""
        super().__init__(**kwargs)
        self._fake = bool(fake)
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
        """The current gap between the fingers' contact surfaces [mm], from finger_joint and GRIPPER_TABLE."""
        deadline = time.monotonic() + 5.0
        while "finger_joint" not in self._joints:  # filled by the executor thread
            if time.monotonic() > deadline:
                raise RuntimeError("no finger_joint in /joint_states")
            time.sleep(0.05)
        return float(np.interp(self._joints["finger_joint"], _ANGLE, _GAP_MM))

    # ---- holding a cube: the fingers alone ----
    def _grasp(self, letter):
        """Close to SQUEEZE_MM below the cube width (the fingers stall on the cube at the driver's gripper_max_force), then
        check that the gap is the cube width: a smaller gap means the fingers closed on nothing (raises RuntimeError)."""
        self.move_gripper_dist(CUBE_MM - SQUEEZE_MM).wait(GRIPPER_TIMEOUT + 1.0)
        if self._fake:
            return
        time.sleep(0.2)  # the last /joint_states after the stall
        gap = self.gripper_mm()
        if abs(gap - CUBE_MM) > GRASP_TOLERANCE_MM:
            raise RuntimeError(f"grasp of cube {letter} missed: the fingers are {gap:.0f} mm apart, the cube is {CUBE_MM:.0f} mm")

    def _release(self, letter, open_mm, duration):
        """Open to `open_mm`; the cube stays where it was put."""
        self.move_gripper_dist(open_mm, duration).wait(GRIPPER_TIMEOUT + 1.0)

    # ---- the cubes and the robot ----
    def reset_cubes(self, cubes):
        """By hand: print where each cube goes (towers bottom to top, by their place in base_link) and wait for Enter."""
        towers = {}
        for letter, (x, y, z) in cubes:
            towers.setdefault((round(x, 3), round(y, 3)), []).append((z, letter))
        print("Rebuild the starting towers by hand (bottom to top), robot's view, left (+y) to right:")
        for (x, y), stack in sorted(towers.items(), key=lambda item: -item[0][1]):
            print(f"  x = {x:.3f} m, y = {y:+.3f} m: {' '.join(letter for _, letter in sorted(stack))}")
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

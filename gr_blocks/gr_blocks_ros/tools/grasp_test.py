"""A first grasp: the Kinect finds the cubes, you pick one, the arm grasps it from above, lifts it, puts it back, lets go
(gr_blocks.launch.py and the Kinect node running, mode real):

    python3 -m gr_blocks_ros.tools.grasp_test --config RESOLVED.json [--depth-mm 25] [--lift-mm 50] [--frames DEPTH.npy RGB.png]

Needs today's table calibration (gr_blocks_ros.tools.table_calibrate: the fingertip length, the table) and a Kinect
calibration (gr_blocks_ros.tools.kinect_calibrate --write). The cubes are seen once, before the arm moves (the arm may
hide them later).

The grasp (the gripper pointing straight down, like table_calibrate's touches):
  1. the gripper opens to OPEN_MM, the arm goes ABOVE_M above the stack's top, the closing axis along one side of the
     cube (the turn of the hand folded into +-45 deg),
  2. straight down until the closed-fingertip point is --depth-mm below the top (never lower than MIN_ABOVE_TABLE_M
     above the table),
  3. the gripper closes on the cube (RealGrArm.grasp: a smaller gap than the cube = a miss: the gripper opens, the arm goes
     up),
  4. straight up --lift-mm, a pause, straight back down, the gripper opens, straight up, back to observe.
q at the prompt: nothing moves. --frames: saved images (kinect_calibrate's depth_*.npy, rgb_*.png) in place of the camera,
for the fake arm.
"""
import argparse
import math
import time

import numpy as np

OPEN_MM = 70.0  # the gripper's gap going down around the cube (45 mm): 12 mm each side for the Kinect's error
ABOVE_M = 0.10  # above the stack's top, before and after
DEPTH_MM = 25.0  # the closed fingertips this far below the top at the grasp (the pads around the cube's upper half)
MIN_ABOVE_TABLE_M = 0.012  # the fingertip point never lower than this above the table
LIFT_MM = 50.0
HOLD_S = 1.0  # the pause with the cube lifted
PLANNED_MOVE_S = 8.0  # as table_calibrate


def grasp_roll(yaw):
    """The hand's turn (Toucher roll) that puts the closing axis along the cube side at `yaw`: the closing axis at roll r is
    (cos r, -sin r), so r = -yaw, folded into (-45, 45] deg (the cube is square)."""
    return -((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def grasp_point(top, table_z, depth_m):
    """The fingertip point at the grasp: depth_m below the top, at least MIN_ABOVE_TABLE_M above the table."""
    return np.array([top[0], top[1], max(top[2] - depth_m, table_z + MIN_ABOVE_TABLE_M)])


def main():
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate as kc
    from gr_blocks_ros.tools.table_calibrate import DOWN, Toucher, corner_difference, newest_table_record
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth-mm", type=float, default=DEPTH_MM, help="the closed fingertips below the top at the grasp")
    parser.add_argument("--lift-mm", type=float, default=LIFT_MM)
    parser.add_argument("--frames", nargs=2, metavar=("DEPTH_NPY", "RGB_PNG"), help="saved images in place of the camera")
    args, rest = parser.parse_known_args()
    table_path, table = newest_table_record()
    kinect_path, kinect = kc.newest_kinect_record()
    if table is None or kinect is None:
        print("needs a table calibration (table_calibrate) and a Kinect calibration (kinect_calibrate --write)")
        return
    tip_m = float(table["measured"]["tip_m"])
    pose = table["config"]["table"]["pose"]
    corner, yaw_t, table_z = np.array(pose["corner"]), math.radians(pose["yaw_deg"]), float(pose["z"])
    print(f"[table] {table_path}: fingertip {tip_m * 1000:.1f} mm, top z {table_z:.4f} m")
    print(f"[kinect] {kinect_path}: rms {kinect['measured']['rms_mm']} mm, scale {kinect['measured']['scale']}")

    if args.frames:
        import cv2
        depth, rgb, K, D = np.load(args.frames[0]).astype(float) / 1000.0, cv2.imread(args.frames[1]), kc.DEFAULT_K, kc.DEFAULT_D
    else:
        print(f"[camera] reading {kc.FRAMES} depth images from {kc.NAMESPACE} ...")
        depth, rgb, K, D, _ = kc.read_frames()
    stacks = kc.stacks_in_base(depth, rgb, K, D, kinect["measured"])
    if not stacks:
        print("no cubes seen on the table")
        return
    for i, st in enumerate(stacks):
        along, across = corner_difference(st["foot"], corner, yaw_t)
        print(f"  {i + 1}: {st['count']} cube(s), {along * 1000:.0f} mm along, {across * 1000:.0f} mm across from C "
              f"(base {st['top'][0]:.3f}, {st['top'][1]:.3f}), top {(st['top'][2] - table_z) * 1000:.0f} mm above the "
              f"table, turned {math.degrees(st['yaw']):+.0f} deg")
    while True:
        line = read_line(f"which stack's top cube to grasp (1-{len(stacks)}), q = quit> ")
        if line is None or line.strip().lower() == "q":
            print("nothing moved")
            return
        try:
            st = stacks[int(line) - 1]
            break
        except (ValueError, IndexError):
            print(f"expected a number 1-{len(stacks)} or q")
    top = np.asarray(st["top"], float)
    roll = grasp_roll(st["yaw"])
    grip = grasp_point(top, table_z, args.depth_mm / 1000)
    above = np.array([top[0], top[1], top[2] + ABOVE_M])

    import rclpy
    rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    from gr_blocks_ros.experiments import experiment as entry
    from gr_blocks_ros.experiments.experiment_base import Experiment
    cfg, experiment_dir = entry.load(rest)
    if cfg.get("mode") != "real":
        print("grasp_test is for the real arm (mode real)")
        return
    e = Experiment(cfg, make_arm(cfg), experiment_dir)
    e.TARGET_DURATION = e.OBSERVE_FK_DURATION = PLANNED_MOVE_S
    e.OBSERVE_TIMEOUT = PLANNED_MOVE_S + 10.0
    t = Toucher(e)
    t.tip_m = tip_m
    try:
        e.setup(scene_cubes=False)
        e.arm.move_gripper_dist(OPEN_MM, 1.5).wait()
        print(f"[grasp] above the cube, the hand turned {math.degrees(roll):+.0f} deg")
        t.go(above, roll)
        print(f"[grasp] down to {(grip[2] - table_z) * 1000:.0f} mm above the table")
        t.go(grip, roll, straight=True, collision=False)
        try:
            e.arm.grasp("cube")
        except RuntimeError as error:
            print(f"[grasp] {error}: opening and going up")
            e.arm.move_gripper_dist(OPEN_MM, 1.5).wait()
            t.go(above, roll, straight=True, collision=False)
            return
        print(f"[grasp] held; lifting {args.lift_mm:.0f} mm")
        t.go(grip - args.lift_mm / 1000 * DOWN, roll, straight=True, collision=False)
        time.sleep(HOLD_S)
        print("[grasp] putting it back")
        t.go(grip, roll, straight=True, collision=False)
        e.arm.release("cube", OPEN_MM, 1.5)
        t.go(above, roll, straight=True, collision=False)
        print("[grasp] done")
    except KeyboardInterrupt:
        print("\nstopped")
    except RuntimeError as error:
        print(f"\nfailed: {error}")
        if e.arm.held:  # never go on holding the cube after a failure
            try:
                e.arm.release(e.arm.held, OPEN_MM, 1.5)
            except RuntimeError as release_error:
                print(f"could not open the gripper: {release_error}")
    finally:
        try:
            e._go_observe()
        except RuntimeError as error:
            print(f"could not return to observe: {error}")


if __name__ == "__main__":
    main()

"""The wrist camera against the gripper, from one cube squared by the gripper (gr_blocks.launch.py, the Kinect node
and kinova_vision running, mode real; one cube on the table, in reach):

    python3 -m gr_blocks_ros.tools.wrist_calibrate --config RESOLVED.json [--write]

  1. the Kinect finds the cube (one cube only),
  2. the gripper squares it where it stands (stack_word's squaring: close, open, up, a quarter turn, down, close,
     open): its centre is then the gripper's centre, its turn the hand's,
  3. two looks from wrist_look's pose (the camera straight above the cube, the fingertips LOOK_TIP_M above its top),
     the hand turned square to the cube and then a quarter turn further: after LOOK_SETTLE_S, LOOK_IMAGES images, the
     face's centre (median) against where camera_info's intrinsics and TF put the squared cube's centre: the shift
     (px). It holds the camera's mount, its image centre and the gripper's centre at once, for the look height; the two
     looks must agree (within AGREE_MM), else the shift is not a constant and nothing is written,
  4. --write: calibration/wrist/<time>.json ("measured": "shift_px", the looks); wrist_look.wrist_intrinsics adds the
     shift to camera_info's image centre. The arm goes back to observe; the cube stays where it was squared.
"""
import argparse
import math
import time

import numpy as np

LOOK_IMAGES = 5
AGREE_MM = 1.5  # the two looks' shifts, in mm at the cube's top, must agree within this


def shift_mm(shift_px, fx, distance_m):
    """A pixel shift as mm at distance_m (looking straight down)."""
    return float(np.linalg.norm(shift_px)) / fx * distance_m * 1000


def main():
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate as kc
    from gr_blocks_ros.tools import wrist_look as wl
    from gr_blocks_ros.tools.grasp_test import ABOVE_M, DEPTH_MM, OPEN_MM, PLANNED_MOVE_S, grasp_roll
    from gr_blocks_ros.tools.stack_word import APPROACH_M, GRIPPER_S, SLOW_M_S, TURN_S, quarter_turn, squared_yaw
    from gr_blocks_ros.tools.table_calibrate import (Toucher, camera_pose, corner_difference, ee_to_camera, gaze_tip,
                                                     newest_table_record, write_record)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write calibration/wrist/<time>.json")
    args, rest = parser.parse_known_args()
    table_path, table = newest_table_record()
    _, kinect = kc.newest_kinect_record()
    if table is None or kinect is None:
        print("needs a table calibration and a Kinect calibration")
        return
    tip_m = float(table["measured"]["tip_m"])
    pose = table["config"]["table"]["pose"]
    corner, yaw_t, table_z = np.array(pose["corner"]), math.radians(pose["yaw_deg"]), float(pose["z"])
    print(f"[kinect] reading {kc.FRAMES} depth images from {kc.NAMESPACE} ...")
    depth, rgb, K, D, _ = kc.read_frames()
    stacks = kc.stacks_in_base(depth, rgb, K, D, kinect["measured"])
    if len(stacks) != 1 or stacks[0]["count"] != 1:
        print(f"expected one cube alone on the table, seen {len(stacks)} stack(s): leave one cube and run again")
        return
    st = stacks[0]
    along, across = corner_difference(st["foot"], corner, yaw_t)
    print(f"  the cube: {along * 1000:.0f} mm along, {across * 1000:.0f} mm across from C, turned "
          f"{math.degrees(st['yaw']):+.0f} deg")
    line = read_line("Enter = square it and look, q = quit> ")
    if line is None or line.strip().lower() == "q":
        print("nothing moved")
        return

    import rclpy
    if not rclpy.ok():
        rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    from gr_blocks_ros.experiments import experiment as entry
    from gr_blocks_ros.experiments.experiment_base import Experiment
    cfg, experiment_dir = entry.load(rest)
    if cfg.get("mode") != "real":
        print("wrist_calibrate is for the real arm (mode real)")
        return
    e = Experiment(cfg, make_arm(cfg), experiment_dir)
    e.TARGET_DURATION = e.OBSERVE_FK_DURATION = PLANNED_MOVE_S
    e.OBSERVE_TIMEOUT = PLANNED_MOVE_S + 10.0
    t = Toucher(e)
    t.tip_m = tip_m
    arm = e.arm
    images, info = wl.subscribe_wrist(arm)
    top_z = table_z + kc.CUBE_M
    depth_m = DEPTH_MM / 1000
    up = np.array([0.0, 0.0, APPROACH_M])
    slow = APPROACH_M / SLOW_M_S
    looks = []
    try:
        e.setup(scene_cubes=False)
        wl.wait_images(images, 1, timeout=5.0)
        if not info:
            raise RuntimeError("no wrist camera_info: is kinova_vision running?")
        frame = images[-1][1].header.frame_id
        K0 = wl.wrist_intrinsics(info[-1].k)
        arm.move_gripper_dist(OPEN_MM, GRIPPER_S).wait()

        xy = np.asarray(st["foot"][:2], float)
        roll = grasp_roll(st["yaw"])
        grip = np.array([*xy, top_z - depth_m])
        print("[square] the cube where it stands")
        t.go([*xy, top_z + ABOVE_M], roll)
        t.go(grip + up, roll, straight=True, collision=False)
        t.go(grip, roll, straight=True, collision=False, duration=slow)
        arm.grasp("cube")
        arm.release("cube", OPEN_MM, GRIPPER_S)
        t.go(grip + up, roll, straight=True, collision=False, duration=slow)
        roll = quarter_turn(roll)
        t.go(grip + up, roll, straight=True, collision=False, duration=TURN_S)
        t.go(grip, roll, straight=True, collision=False, duration=slow)
        arm.grasp("cube")
        arm.release("cube", OPEN_MM, GRIPPER_S)
        t.go(grip + up, roll, straight=True, collision=False, duration=slow)
        cube_yaw = squared_yaw(roll)
        known = np.array([*xy, top_z])
        print(f"[square] done: the cube's centre is the gripper's, turned {math.degrees(cube_yaw):+.1f} deg")

        p_ee_cam = ee_to_camera(arm, frame)
        for k, r in enumerate((grasp_roll(cube_yaw), quarter_turn(grasp_roll(cube_yaw)))):
            t.go(gaze_tip([*xy, top_z + wl.LOOK_TIP_M], r, p_ee_cam, t.tip_m), r, straight=True, collision=False)
            time.sleep(wl.LOOK_SETTLE_S)
            T = camera_pose(arm, frame)
            expected = wl.project(known, K0, T)
            uvs = []
            for bgr in wl.wait_images(images, LOOK_IMAGES):
                face = wl.find_face(bgr, expected)
                if face is not None:
                    uvs.append(face[0][0])
            if len(uvs) < LOOK_IMAGES // 2 + 1:
                raise RuntimeError(f"look {k + 1}: the cube's face was found in {len(uvs)} of {LOOK_IMAGES} images")
            uv = np.median(uvs, axis=0)
            shift = uv - expected
            dist = T[2, 3] - top_z
            looks.append({"roll_deg": round(math.degrees(r), 2), "found_px": [round(float(v), 2) for v in uv],
                          "expected_px": [round(float(v), 2) for v in expected],
                          "shift_px": [round(float(v), 2) for v in shift], "camera_above_top_m": round(float(dist), 4)})
            print(f"[look {k + 1}/2] hand turned {math.degrees(r):+.0f} deg: the face at pixel ({uv[0]:.1f}, {uv[1]:.1f}), "
                  f"the squared cube expected at ({expected[0]:.1f}, {expected[1]:.1f}): shift ({shift[0]:+.1f}, "
                  f"{shift[1]:+.1f}) px = {shift_mm(shift, K0[0], dist):.1f} mm (camera {dist * 1000:.0f} mm above)")
    except KeyboardInterrupt:
        print("\nstopped")
    except RuntimeError as error:
        print(f"\nfailed: {error}")
        if arm.held:
            try:
                arm.release(arm.held, OPEN_MM, 1.5)
            except RuntimeError as release_error:
                print(f"could not open the gripper: {release_error}")
    finally:
        try:
            e._go_observe()
        except RuntimeError as error:
            print(f"could not return to observe: {error}")
    if len(looks) < 2:
        print("nothing written")
        return
    s1, s2 = (np.array(lk["shift_px"]) for lk in looks)
    dist = looks[0]["camera_above_top_m"]
    apart = shift_mm(s1 - s2, K0[0], dist)
    shift = (s1 + s2) / 2
    print(f"[wrist] shift ({shift[0]:+.1f}, {shift[1]:+.1f}) px = {shift_mm(shift, K0[0], dist):.1f} mm at the look "
          f"height; the two looks {apart:.1f} mm apart")
    if apart > AGREE_MM:
        print(f"the looks differ by more than {AGREE_MM} mm: the shift is not a constant of the camera; nothing written")
        return
    if not args.write:
        print("nothing written (add --write)")
        return
    path = write_record("wrist", {"config": {}, "measured": {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "shift_px": [round(float(v), 2) for v in shift],
        "camera_info_k": [round(float(v), 3) for v in K0], "looks": looks, "look_tip_m": wl.LOOK_TIP_M,
        "table_calibration": table_path}})
    print(f"written {path}")


if __name__ == "__main__":
    main()

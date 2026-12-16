"""Look at one cube with the wrist camera from straight above, and compare with the Kinect (gr_blocks.launch.py, the
Kinect node and kinova_vision running, mode real):

    python3 -m gr_blocks_ros.tools.wrist_look --config RESOLVED.json [--frames DEPTH.npy RGB.png]

  1. the Kinect reads the scene; you choose a stack,
  2. a planned move puts the wrist camera (not the gripper) straight above the stack's centre, the hand turned square to
     the cube, the fingertips LOOK_TIP_M above its top (the camera is about 22 cm further up: it sits on the wrist),
  3. for WATCH_S after the arm stops, every wrist image: the blue silhouette nearest the image centre, holes filled, its
     minAreaRect; its centre on the plane of the cube's top (camera pose from TF, intrinsics from camera_info),
  4. printed: the centre in each image against the time since the stop (how long the arm shakes: the time a look
     costs); then, from the images after SETTLE_S: the Kinect's cube projected into the image against the one found
     (px), the found centre against the Kinect's (mm, base_link and table), the face's size (45 mm if the intrinsics
     and the height are right) and the focal length that would give 45 mm, the turn found against the Kinect's,
  5. saved: /tmp/gr_blocks_logs/wrist/look_<time>.png (the face found green, the Kinect's projected red). The arm
     goes back to observe.
Nothing is written to the calibration.
"""
import argparse
import math
import os
import time

import numpy as np

LOOK_TIP_M = 0.06  # the open fingertips this far above the cube's top while looking
WATCH_S = 4.0  # images are read for this long after the arm stops
SETTLE_S = 2.0  # the images after this are used for the comparison
MIN_PIXELS = 2000  # a blue silhouette smaller than this is not the cube (at ~27 cm the face is ~200 x 200 px)
KEEP_EVERY = 3  # of the wrist images (about 30 Hz), every third is kept
MAX_KEPT = 60  # the newest this many are kept
LOOK_SETTLE_S = 0.5  # after the arm stops (2026-12-15: still 2 mm off at 0.04 s, within 0.2 mm from 0.34 s)
QUICK_SETTLE_S = 0.25  # stack_word's looks: images arriving after this, every image kept (30 Hz), the median of 3
LOOK_IMAGES = 3
MAX_CORRECTION_M = 0.025  # a face found further than this from where it was expected is taken as not found
OUT_DIR = "/tmp/gr_blocks_logs/wrist"


def newest_wrist_record(folder=None):
    """(path, record) of the newest wrist camera calibration (tools/wrist_calibrate), or (None, None)."""
    import json
    from gr_blocks_ros import config
    path = config.calibration_files(folder).get("wrist")
    if path is None:
        return None, None
    with open(path) as f:
        return path, json.load(f)


def wrist_intrinsics(info_k, record=None):
    """(fx, fy, cx, cy): camera_info's, the image centre (cx, cy) moved by the wrist calibration's shift if there is
    one (it takes in the camera's mount and the gripper's centre too, at the look height)."""
    fx, fy, cx, cy = info_k[0], info_k[4], info_k[2], info_k[5]
    if record is not None:
        du, dv = record["measured"]["shift_px"]
        cx, cy = cx + du, cy + dv
    return fx, fy, cx, cy


def subscribe_wrist(arm, keep_every=KEEP_EVERY, max_kept=MAX_KEPT):
    """Subscribe to the wrist camera on the arm's node: (images [(monotonic time, msg)], every keep_every-th, the
    newest max_kept; infos [CameraInfo])."""
    from sensor_msgs.msg import CameraInfo, Image
    from gr_blocks_ros.tools.table_calibrate import CAMERA_INFO_TOPIC, CAMERA_TOPIC
    images, info, count = [], [], [0]

    def on_image(m):  # 30 Hz of 1280 x 720: memory
        count[0] += 1
        if count[0] % keep_every == 0:
            images.append((time.monotonic(), m))
            del images[:-max_kept]
    arm.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, lambda m: info.append(m), 1)
    arm.create_subscription(Image, CAMERA_TOPIC, on_image, 5)
    return images, info


def wait_images(images, n, timeout=3.0):
    """The next n images (BGR) that arrive from now on."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        new = [m for when, m in list(images) if when > t0]
        if len(new) >= n:
            return [image_to_bgr(m) for m in new[:n]]
        time.sleep(0.02)
    raise RuntimeError("the wrist camera sent too few images: is kinova_vision running?")


def read_face(arm, images, K, frame, xy, top_z, yaw_guess, n=LOOK_IMAGES, settle=LOOK_SETTLE_S,
              max_off=MAX_CORRECTION_M):
    """The arm at a look pose (the camera above the cube at xy, top at top_z): after `settle`, n images; the face's
    (centre xy, yaw folded near yaw_guess) by median, or None (found in fewer than half, or more than max_off from xy).
    """
    from gr_blocks_ros.tools.table_calibrate import camera_pose
    time.sleep(settle)
    T = camera_pose(arm, frame)
    expected = project(np.array([xy[0], xy[1], top_z]), K, T)
    found = []
    for bgr in wait_images(images, n):
        face = find_face(bgr, expected)
        if face is not None:
            centre, _, yaw = face_on_plane(face[1], K, T, top_z)
            yaw = (yaw - yaw_guess + math.pi / 4) % (math.pi / 2) - math.pi / 4 + yaw_guess
            found.append((centre[:2], yaw))
    if len(found) < n // 2 + 1:
        return None
    c = np.median([f[0] for f in found], axis=0)
    if np.linalg.norm(c - np.asarray(xy[:2])) > max_off:
        return None
    return c, float(np.median([f[1] for f in found]))


def image_to_bgr(msg):
    """sensor_msgs/Image (rgb8, bgr8) -> BGR numpy array."""
    data = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    image = data.reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return image[..., ::-1].copy()
    if msg.encoding == "bgr8":
        return image.copy()
    raise ValueError(f"image encoding {msg.encoding!r}: expected rgb8 or bgr8")


def find_face(bgr, near):
    """The blue silhouette whose centre is nearest pixel `near` (holes filled): (minAreaRect ((u, v), (w, h), angle),
    its corners (4 x 2), the mask) or None."""
    import cv2
    from gr_blocks_ros.tools.kinect_calibrate import cube_color_mask
    mask = cube_color_mask(bgr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_d = None, None
    for c in contours:
        if cv2.contourArea(c) < MIN_PIXELS:
            continue
        rect = cv2.minAreaRect(c)
        d = math.dist(rect[0], near)
        if best is None or d < best_d:
            best, best_d = (rect, c), d
    if best is None:
        return None
    rect, c = best
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [c], -1, 1, -1)
    return rect, cv2.boxPoints(rect), filled


def pixel_on_plane(uv, K, T_base_cam, z):
    """The point (base_link) where the ray through pixel uv (an optical frame: x right, y down, z forward) meets the
    plane at height z."""
    fx, fy, cx, cy = K
    ray = T_base_cam[:3, :3] @ np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    origin = T_base_cam[:3, 3]
    return origin + (z - origin[2]) / ray[2] * ray


def project(p, K, T_base_cam):
    """Pixel (u, v) of the base_link point p."""
    fx, fy, cx, cy = K
    q = np.linalg.inv(T_base_cam) @ np.append(p, 1.0)
    return np.array([fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy])


def face_on_plane(corners, K, T_base_cam, z):
    """(centre (base_link), the two side lengths m, a side's yaw folded into [-45, 45) deg) of the face whose image
    corners are `corners`, on the plane at height z."""
    P = np.array([pixel_on_plane(c, K, T_base_cam, z) for c in corners])
    s1, s2 = P[1] - P[0], P[2] - P[1]
    yaw = math.atan2(s1[1], s1[0])
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return P.mean(axis=0), (float(np.linalg.norm(s1[:2])), float(np.linalg.norm(s2[:2]))), yaw


def main():
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate as kc
    from gr_blocks_ros.tools.grasp_test import OPEN_MM, PLANNED_MOVE_S, grasp_roll
    from gr_blocks_ros.tools.table_calibrate import (CAMERA_INFO_TOPIC, CAMERA_TOPIC, Toucher, camera_pose,
                                                     corner_difference, ee_to_camera, gaze_tip, newest_table_record)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", nargs=2, metavar=("DEPTH_NPY", "RGB_PNG"), help="saved Kinect images")
    args, rest = parser.parse_known_args()
    _, table = newest_table_record()
    _, kinect = kc.newest_kinect_record()
    if table is None or kinect is None:
        print("needs a table calibration and a Kinect calibration")
        return
    tip_m = float(table["measured"]["tip_m"])
    pose = table["config"]["table"]["pose"]
    corner, yaw_t, table_z = np.array(pose["corner"]), math.radians(pose["yaw_deg"]), float(pose["z"])
    if args.frames:
        import cv2
        depth, rgb, K, D = np.load(args.frames[0]).astype(float) / 1000.0, cv2.imread(args.frames[1]), kc.DEFAULT_K, kc.DEFAULT_D
    else:
        print(f"[kinect] reading {kc.FRAMES} depth images from {kc.NAMESPACE} ...")
        depth, rgb, K, D, _ = kc.read_frames()
    stacks = kc.stacks_in_base(depth, rgb, K, D, kinect["measured"])
    if not stacks:
        print("no cubes seen on the table")
        return
    for i, st in enumerate(stacks):
        along, across = corner_difference(st["foot"], corner, yaw_t)
        print(f"  {i + 1}: {st['count']} cube(s), {along * 1000:.0f} mm along, {across * 1000:.0f} mm across from C, "
              f"turned {math.degrees(st['yaw']):+.0f} deg")
    while True:
        line = read_line(f"which stack to look at (1-{len(stacks)}), q = quit> ")
        if line is None or line.strip().lower() == "q":
            print("nothing moved")
            return
        try:
            st = stacks[int(line) - 1]
            break
        except (ValueError, IndexError):
            print(f"expected a number 1-{len(stacks)} or q")
    top = np.array([st["foot"][0], st["foot"][1], table_z + st["count"] * kc.CUBE_M])
    roll = grasp_roll(st["yaw"])

    import cv2
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    from gr_blocks_ros.experiments import experiment as entry
    from gr_blocks_ros.experiments.experiment_base import Experiment
    cfg, experiment_dir = entry.load(rest)
    if cfg.get("mode") != "real":
        print("wrist_look is for the real arm (mode real)")
        return
    e = Experiment(cfg, make_arm(cfg), experiment_dir)
    e.TARGET_DURATION = e.OBSERVE_FK_DURATION = PLANNED_MOVE_S
    e.OBSERVE_TIMEOUT = PLANNED_MOVE_S + 10.0
    t = Toucher(e)
    t.tip_m = tip_m
    arm = e.arm
    images, info = subscribe_wrist(arm)
    wrist_path, wrist = newest_wrist_record()
    try:
        e.setup(scene_cubes=False)
        deadline = time.monotonic() + 5.0
        while (not images or not info) and time.monotonic() < deadline:
            time.sleep(0.05)
        if not images or not info:
            raise RuntimeError(f"no images on {CAMERA_TOPIC} / {CAMERA_INFO_TOPIC}: is kinova_vision running?")
        frame = images[-1][1].header.frame_id
        Kw = wrist_intrinsics(info[-1].k, wrist)
        print(f"[look] wrist intrinsics fx {Kw[0]:.0f}, fy {Kw[1]:.0f}, cx {Kw[2]:.1f}, cy {Kw[3]:.1f} "
              f"({'camera_info, the centre shifted by ' + wrist_path if wrist else 'camera_info; no wrist calibration'})")
        arm.move_gripper_dist(OPEN_MM, 1.5).wait()
        target = gaze_tip([top[0], top[1], top[2] + LOOK_TIP_M], roll, ee_to_camera(arm, frame), t.tip_m)
        print(f"[look] the camera over the cube, the fingertips {LOOK_TIP_M * 1000:.0f} mm above its top, the hand "
              f"turned {math.degrees(roll):+.0f} deg")
        t.go(target, roll)
        stop = time.monotonic()
        images.clear()
        time.sleep(WATCH_S)
        T_base_cam = camera_pose(arm, frame)
        seen = list(images)
        predicted = project(top, Kw, T_base_cam)
        print(f"[look] camera {(T_base_cam[2, 3] - top[2]) * 1000:.0f} mm above the cube's top; {len(seen)} images in "
              f"{WATCH_S:.0f} s; the Kinect's cube projects to pixel ({predicted[0]:.0f}, {predicted[1]:.0f})")
        found, last = [], None
        for when, msg in seen:
            bgr = image_to_bgr(msg)
            face = find_face(bgr, predicted)
            if face is None:
                continue
            centre, sides, yaw = face_on_plane(face[1], Kw, T_base_cam, top[2])
            found.append((when - stop, face[0], centre, sides, yaw))
            last = (bgr, face)
        if not found:
            print("[look] no blue face found in the wrist images")
        else:
            print("[look] the centre found, per image (time since the stop: base_link x, y mm):")
            for dt, _, c, _, _ in found[::max(1, len(found) // 12)]:
                print(f"  {dt:4.2f} s: {c[0] * 1000:7.1f}, {c[1] * 1000:7.1f}")
            late = [f for f in found if f[0] >= SETTLE_S] or found
            uv = np.median([f[1][0] for f in late], axis=0)
            c = np.median([f[2] for f in late], axis=0)
            sides = np.median([f[3] for f in late], axis=0)
            yaw = float(np.median([f[4] for f in late]))
            spread = np.ptp([f[2][:2] for f in late], axis=0) * 1000
            d = (c - top)[:2] * 1000
            da, dc = corner_difference(c[:2], corner, yaw_t) - np.array(corner_difference(top[:2], corner, yaw_t))
            size_px = float(np.median([max(f[1][1]) for f in late]))
            dist = T_base_cam[2, 3] - top[2]
            print(f"[look] after {SETTLE_S:.0f} s ({len(late)} images; spread {spread[0]:.1f} x {spread[1]:.1f} mm):")
            print(f"  pixel: found ({uv[0]:.0f}, {uv[1]:.0f}), the Kinect's ({predicted[0]:.0f}, {predicted[1]:.0f})")
            print(f"  centre: the wrist camera minus the Kinect: x {d[0]:+.1f}, y {d[1]:+.1f} mm "
                  f"({da * 1000:+.1f} mm along, {dc * 1000:+.1f} mm across)")
            print(f"  face: {sides[0] * 1000:.1f} x {sides[1] * 1000:.1f} mm (a cube: 45); the focal length for 45 mm: "
                  f"{Kw[0] * kc.CUBE_M / (max(sides) or 1):.0f} px (camera_info: {Kw[0]:.0f})"
                  f"  [{size_px:.0f} px at {dist * 1000:.0f} mm]")
            print(f"  turn: found {math.degrees(yaw):+.1f} deg, the Kinect's {math.degrees(st['yaw']):+.1f} deg")
            bgr, face = last
            view = bgr.copy()
            cv2.drawContours(view, [face[1].astype(int)], -1, (0, 255, 0), 2)
            cv2.drawMarker(view, tuple(int(v) for v in uv), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.drawMarker(view, tuple(int(v) for v in predicted), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            os.makedirs(OUT_DIR, exist_ok=True)
            path = os.path.join(OUT_DIR, f"look_{time.strftime('%Y-%m-%d_%H%M%S')}.png")
            cv2.imwrite(path, view)
            print(f"[look] {path}: the face found (green), the Kinect's cube (red cross)")
            kc.show_image(path)
    except KeyboardInterrupt:
        print("\nstopped")
    except RuntimeError as error:
        print(f"\nfailed: {error}")
    finally:
        try:
            e._go_observe()
        except RuntimeError as error:
            print(f"could not return to observe: {error}")


if __name__ == "__main__":
    main()

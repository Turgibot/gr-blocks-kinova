"""The Kinect's pose in base_link, from cubes placed at known table positions (no arm moves; read-only on the camera):

    python3 -m gr_blocks_ros.tools.kinect_calibrate [--cube ALONG ACROSS COUNT ...] [--frames DEPTH.npy RGB.png]
                                                    [--write]

Before: the table calibrated today (gr_blocks_ros.tools.table_calibrate: corner C, yaw, top z in base_link), the Kinect
running (ros2 run kinect_ros2 kinect_ros2_node, namespace /kinect: registered depth, so depth and RGB share the RGB
intrinsics), the cubes placed at LAYOUT (or the --cube ones): ALONG ACROSS m from C (as table_calibrate --touch-at), the
cube's centre, its edges parallel to the table's; COUNT = 1 for a single cube, 2 for a stack of two. Nothing else on
the table, no hands in view.

Steps:
  1. read FRAMES depth images (the per-pixel median: less noise) and one RGB image,
  2. the table plane (RANSAC + least squares) in the camera: the height of every pixel above the table,
  3. the stacks: pixels MIN_HEIGHT_M or more above the table, in connected blobs of MIN_PIXELS or more; per blob its top
     face (within TOP_BAND_M of its top), the face's centre (each pixel weighted by depth^2, the area it covers, so the
     near side does not pull the centre), its number of cubes (top height / cube size), and its foot (the top centre
     moved down onto the table plane),
  4. which blob is which cube: every assignment with the right cube counts is tried, the one with the smallest error wins,
  5. the fit: base = s * R * camera + t (Umeyama: a similarity, 7 numbers) on the tops and the feet. s takes up the
     Kinect's depth-scale / focal-length error (2026-12-15: the table's long edge measured 1037 mm instead of 1000),
  6. each cube's error (fitted top minus the table calibration's top, mm), and an overlay image: the table's outline and
     10 cm grid from the fit, drawn on the RGB image (check its corners by eye), saved under OUT_DIR.
--write: write calibration/kinect/<YYYY-MM-DD_HHMMSS>.json (its "config" is empty: no config key reads it yet; the pose is
under "measured"). Without it nothing is written but the overlay.
--frames DEPTH.npy RGB.png: use saved images (depth in mm, uint16 640 x 480) in place of the camera, with DEFAULT_K.

Truth (base_link): a cube's top centre = table_xy(C, yaw, along, across) at z = top z + COUNT * cube size; its foot =
the same (x, y) at the top z.
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np

LAYOUT = ((0.10, 0.10, 1), (0.45, 0.10, 1), (0.10, 0.40, 1), (0.35, 0.35, 2))  # (along, across m from C, cubes)
CUBE_M = 0.045  # the cubes' edge
FRAMES = 15  # depth images; their per-pixel median is used
PLANE_TOL_M = 0.008  # a pixel this close to the plane belongs to the table (Kinect v1 noise at ~1 m: a few mm)
PLANE_ITERS = 400
MAX_RANGE_M = 1.6  # depth beyond this is not used for the plane (the floor, the room)
MIN_HEIGHT_M = 0.015  # a pixel this high above the table belongs to a cube
MAX_HEIGHT_M = 0.25  # higher than this: not a cube (a person, the room)
TOP_BAND_M = 0.010  # a blob's top face: its pixels within this of its top height, and facing up:
TOP_NORMAL_DEG = 35.0  # their surface normal within this of the table's (else the side faces' upper strip, seen from
# this low, pulled the centre 7-11 mm toward the camera: synthetic test, 2026-12-15)
NORMAL_STEP = 3  # pixels: the surface normal from the neighbours this far left/right and up/down (less noise)
MIN_PIXELS = 60  # smaller blobs are noise (a cube at 1 m covers several hundred pixels)
MAX_ERROR_MM = 5.0  # a cube's error above this is reported
NAMESPACE = "/kinect"
DEFAULT_K = (526.6, 526.6, 318.5, 241.2)  # kinect_ros2's calibration_rgb.yaml (fx, fy, cx, cy)
DEFAULT_D = (0.103, -0.186, 0.0, 0.0, 0.0)
OUT_DIR = "/tmp/gr_blocks_logs/kinect"


# ================= geometry (no ROS) =================
def pixel_rays(K, D, shape):
    """H x W x 3: each pixel's ray (x, y, 1) in the camera (undistorted with D)."""
    import cv2
    h, w = shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    pts = cv2.undistortPoints(np.dstack([u, v]).reshape(-1, 1, 2), Km, np.asarray(D, float))
    return np.dstack([pts.reshape(h, w, 2), np.ones((h, w))])


def depth_points(depth_m, rays):
    """H x W x 3 camera points; depth 0 (no reading) gives the point (0, 0, 0)."""
    return rays * depth_m[..., None]


def fit_plane(P, valid, tol=PLANE_TOL_M, iters=PLANE_ITERS, seed=0):
    """(n, d) of the largest plane among the valid points: height = n . p + d, positive toward the camera."""
    pts = P[valid]
    rng = np.random.default_rng(seed)
    best = (-1, None, None)
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        k = int((np.abs(pts @ n + d) < tol).sum())
        if k > best[0]:
            best = (k, n, d)
    _, n, d = best
    inliers = pts[np.abs(pts @ n + d) < tol]
    centre = inliers.mean(0)
    n = np.linalg.svd(inliers - centre, full_matrices=False)[2][2]
    d = -n @ centre
    if d < 0:  # the camera (the origin) is above the table: its height d must be positive
        n, d = -n, -d
    return n, float(d)


def surface_normals(P, valid, k=NORMAL_STEP):
    """H x W x 3 unit normals from the neighbours k pixels away (0 where a neighbour has no depth)."""
    h, w, _ = P.shape
    N = np.zeros_like(P)
    dx = P[k:h - k, 2 * k:] - P[k:h - k, :w - 2 * k]
    dy = P[2 * k:, k:w - k] - P[:h - 2 * k, k:w - k]
    c = np.cross(dx, dy)
    ok = valid[k:h - k, 2 * k:] & valid[k:h - k, :w - 2 * k] & valid[2 * k:, k:w - k] & valid[:h - 2 * k, k:w - k]
    norm = np.linalg.norm(c, axis=2)
    ok &= norm > 0
    c[ok] /= norm[ok][:, None]
    c[~ok] = 0
    N[k:h - k, k:w - k] = c
    return N


def count_guess(top_height, cube=CUBE_M):
    """The number of cubes in a stack whose top is `top_height` above the table."""
    return max(1, int(round(top_height / cube)))


def find_stacks(P, valid, n, d, cube=CUBE_M, min_pixels=MIN_PIXELS):
    """The blobs above the table: [{"top", "foot" (camera m), "count", "pixels", "pixel" (u, v of the top)}], by size."""
    import cv2
    height = P @ n + d
    mask = valid & (height > MIN_HEIGHT_M) & (height < MAX_HEIGHT_M)
    # an opening: thin specks and threads (flying pixels) go, the blobs keep their outline (an erosion alone took a
    # pixel off the far edge, several mm there, and pulled the centre toward the camera)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    up = np.abs(surface_normals(P, valid) @ n) > math.cos(math.radians(TOP_NORMAL_DEG))
    k, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    origin = -d * n  # the table plane's point under the camera, and two axes in it
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    stacks = []
    for i in range(1, k):
        if stats[i, cv2.CC_STAT_AREA] < min_pixels:
            continue
        sel = labels == i
        h = height[sel]
        top_h = float(np.percentile(h, 95))
        face = sel & up & (np.abs(height - top_h) < TOP_BAND_M)
        if face.sum() < 5:
            continue
        top_height = float(np.median(height[face]))
        # the centre: every pixel of the blob (top and sides) dropped onto the table plane fills the cube's square
        # footprint (the sides fall on its outline), whatever the view; the centre of the smallest rectangle around
        # them. (The top face's own pixels: its far edge, foreshortened, lost more mm to the outline than its near
        # edge, and the centre came 3-11 mm toward the camera: synthetic test, 2026-12-15.)
        p = P[sel]
        flat = np.column_stack([(p - origin) @ e1, (p - origin) @ e2])
        keep = np.linalg.norm(flat - np.median(flat, axis=0), axis=1) < 1.5 * cube * count_guess(top_height, cube)
        (fx, fy), (w, l), _ = cv2.minAreaRect(flat[keep].astype(np.float32))
        foot = origin + fx * e1 + fy * e2
        vs, us = np.nonzero(face)
        stacks.append({"top": foot + top_height * n, "foot": foot, "count": count_guess(top_height, cube),
                       "height_mm": round(top_height * 1000, 1), "footprint_mm": [round(w * 1000, 1), round(l * 1000, 1)],
                       "pixels": int(sel.sum()), "pixel": (float(us.mean()), float(vs.mean()))})
    return sorted(stacks, key=lambda s: -s["pixels"])


def truth_points(layout, corner, yaw, table_z, cube=CUBE_M):
    """[(top, foot)] in base_link for the layout's cubes."""
    from gr_blocks_ros.tools.table_calibrate import table_xy
    out = []
    for along, across, count in layout:
        x, y = table_xy(corner, yaw, along, across)
        out.append((np.array([x, y, table_z + count * cube]), np.array([x, y, table_z])))
    return out


def umeyama(src, dst):
    """(s, R, t) minimising |dst - (s R src + t)|^2 (Umeyama 1991); src, dst: N x 3."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = float(np.trace(np.diag(S) @ E) / (a ** 2).sum(axis=1).mean())
    return s, R, md - s * R @ ms


def match_and_fit(stacks, truth, layout):
    """The assignment of blobs to cubes (same cube count) with the smallest fit error.
    Returns (order: blob index per cube, s, R, t, rms m) or None."""
    best = None
    for order in itertools.permutations(range(len(stacks)), len(truth)):
        if any(stacks[j]["count"] != layout[i][2] for i, j in enumerate(order)):
            continue
        src = [p for j in order for p in (stacks[j]["top"], stacks[j]["foot"])]
        dst = [p for top, foot in truth for p in (top, foot)]
        s, R, t = umeyama(src, dst)
        rms = float(np.sqrt(np.mean(np.sum((np.asarray(dst) - (s * (R @ np.asarray(src).T).T + t)) ** 2, axis=1))))
        if best is None or rms < best[4]:
            best = (order, s, R, t, rms)
    return best


def camera_pose(s, R, t):
    """4 x 4 T_base_camera (rotation and translation; the scale s is kept apart: base = s R cam + t)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def draw_overlay(rgb, K, D, s, R, t, corner, yaw, table_z, size, stacks, truth):
    """The RGB image (BGR) with the table's outline and 10 cm grid, the cubes' true tops (red) and the blobs (green)."""
    import cv2
    from gr_blocks_ros.tools.table_calibrate import table_xy
    img = rgb.copy()
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)

    def proj(points):
        cam = (R.T @ (np.asarray(points, float) - t).T).T / s
        cam = cam[cam[:, 2] > 0.05]
        if not len(cam):
            return []
        px, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), Km, np.asarray(D, float))
        return [tuple(int(round(c)) for c in p) for p in px.reshape(-1, 2)]

    def line(a0, c0, a1, c1, color, width=1):
        pts = [(*table_xy(corner, yaw, a0 + (a1 - a0) * f, c0 + (c1 - c0) * f), table_z) for f in np.linspace(0, 1, 30)]
        p = proj(pts)
        for q0, q1 in zip(p, p[1:]):
            cv2.line(img, q0, q1, color, width)

    L, W = size
    for a in np.arange(0.1, L - 1e-6, 0.1):
        line(a, 0, a, W, (200, 200, 200))
    for c in np.arange(0.1, W - 1e-6, 0.1):
        line(0, c, L, c, (200, 200, 200))
    for a0, c0, a1, c1 in ((0, 0, L, 0), (L, 0, L, W), (L, W, 0, W), (0, W, 0, 0)):
        line(a0, c0, a1, c1, (0, 255, 255), 2)
    for i, (top, foot) in enumerate(truth):
        p = proj([top, foot])
        if len(p) == 2:
            cv2.line(img, p[0], p[1], (0, 0, 255), 2)
            cv2.circle(img, p[0], 5, (0, 0, 255), 2)
            cv2.putText(img, str(i + 1), (p[0][0] + 7, p[0][1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for st in stacks:
        cv2.drawMarker(img, tuple(int(round(c)) for c in st["pixel"]), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
    return img


# ================= the camera (ROS, read-only) =================
def read_frames(frames=FRAMES, timeout=20.0):
    """(depth m (per-pixel median of `frames` images, 0 = none), rgb (BGR), K, D, frame_id) from the Kinect topics."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    rclpy.init()
    node = rclpy.create_node("kinect_calibrate_readonly")
    got = {"depth": [], "rgb": None, "info": None}

    def on_depth(m):
        if len(got["depth"]) < frames:
            got["depth"].append(np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).copy())

    def on_rgb(m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
        got["rgb"] = a[..., ::-1].copy() if m.encoding == "rgb8" else a.copy()

    def on_info(m):
        got["info"] = m

    node.create_subscription(Image, f"{NAMESPACE}/depth/image_raw", on_depth, qos_profile_sensor_data)
    node.create_subscription(Image, f"{NAMESPACE}/image_raw", on_rgb, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, f"{NAMESPACE}/camera_info", on_info, qos_profile_sensor_data)
    end = time.time() + timeout
    while time.time() < end and (len(got["depth"]) < frames or got["rgb"] is None or got["info"] is None):
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    if len(got["depth"]) < frames or got["rgb"] is None or got["info"] is None:
        raise RuntimeError(f"from {NAMESPACE}: {len(got['depth'])} depth images, rgb {got['rgb'] is not None}, "
                           f"camera_info {got['info'] is not None} in {timeout:.0f} s: is the Kinect node running "
                           "(and on this ROS_DOMAIN_ID)?")
    stack = np.stack(got["depth"]).astype(float)
    stack[stack == 0] = np.nan
    import warnings
    with warnings.catch_warnings():  # pixels with no reading in any image: "All-NaN slice", they become 0
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = np.nan_to_num(np.nanmedian(stack, axis=0), nan=0.0) / 1000.0
    info = got["info"]
    K = (info.k[0], info.k[4], info.k[2], info.k[5])
    D = tuple(info.d) if len(info.d) else DEFAULT_D
    return depth, got["rgb"], K, D, info.header.frame_id


# ================= main =================
def calibrate(depth, rgb, K, D, layout, corner, yaw, table_z, size):
    """Everything from the images to the fit. Returns (result dict, overlay image) or raises RuntimeError."""
    rays = pixel_rays(K, D, depth.shape)
    P = depth_points(depth, rays)
    valid = (depth > 0) & (depth < MAX_RANGE_M)
    n, d = fit_plane(P, valid)
    stacks = find_stacks(P, depth > 0, n, d)
    print(f"[plane] the camera is {d * 1000:.0f} mm above the table, tilted "
          f"{math.degrees(math.acos(min(1.0, abs(n[2])))):.1f} deg from looking straight down")
    print(f"[stacks] {len(stacks)} found: " + "; ".join(
        f"{st['count']} cube(s) at pixel ({st['pixel'][0]:.0f}, {st['pixel'][1]:.0f}), top {st['height_mm']:.0f} mm, "
        f"{st['pixels']} px" for st in stacks))
    if len(stacks) < len(layout):
        raise RuntimeError(f"{len(stacks)} stacks seen, {len(layout)} placed: are they all in view, apart, and is the "
                           "table clear of other things?")
    truth = truth_points(layout, corner, yaw, table_z)
    best = match_and_fit(stacks, truth, layout)
    if best is None:
        raise RuntimeError("no assignment of the stacks to the layout with the right cube counts (a stack's count is "
                           "its top height / cube size: see the heights above)")
    order, s, R, t, rms = best
    errors = []
    for i, ((top, _), j) in enumerate(zip(truth, order)):
        e = (s * R @ stacks[j]["top"] + t) - top
        errors.append([round(float(v) * 1000, 1) for v in e])
        flag = "  <-- more than %.0f mm" % MAX_ERROR_MM if np.linalg.norm(e) * 1000 > MAX_ERROR_MM else ""
        print(f"[cube {i + 1}] {layout[i][0] * 1000:.0f} mm along, {layout[i][1] * 1000:.0f} mm across, x{layout[i][2]}: "
              f"error ({e[0] * 1000:+.1f}, {e[1] * 1000:+.1f}, {e[2] * 1000:+.1f}) mm = {np.linalg.norm(e) * 1000:.1f} mm{flag}")
    T = camera_pose(s, R, t)
    print(f"[fit] scale {s:.4f}, rms {rms * 1000:.1f} mm over {2 * len(truth)} points (tops and feet); the camera at "
          f"({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m in base_link")
    overlay = draw_overlay(rgb, K, D, s, R, t, corner, yaw, table_z, size, [stacks[j] for j in order], truth)
    result = {"T_base_camera": [[round(float(v), 6) for v in row] for row in T], "scale": round(s, 5),
              "rms_mm": round(rms * 1000, 2), "cube_errors_mm": errors, "layout": [list(c) for c in layout],
              "intrinsics": [round(float(v), 3) for v in K], "distortion": [round(float(v), 5) for v in D],
              "plane_camera": {"n": [round(float(v), 5) for v in n], "d": round(d, 5)},
              "stacks": [{k: (v.round(5).tolist() if isinstance(v, np.ndarray) else v) for k, v in stacks[j].items()}
                         for j in order]}
    return result, overlay


def main():
    import cv2
    from gr_blocks_ros.tools.table_calibrate import newest_table_record, write_record
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cube", nargs=3, type=float, action="append", metavar=("ALONG", "ACROSS", "COUNT"),
                        help="a placed cube or stack (m from C, number of cubes); repeat; default LAYOUT")
    parser.add_argument("--frames", nargs=2, metavar=("DEPTH_NPY", "RGB_PNG"), help="saved images in place of the camera")
    parser.add_argument("--write", action="store_true", help="write calibration/kinect/<time>.json")
    args = parser.parse_args()
    layout = [(a, c, int(k)) for a, c, k in args.cube] if args.cube else list(LAYOUT)
    if len(layout) < 3:
        parser.error("at least 3 cubes or stacks")
    record_path, record = newest_table_record()
    if record is None:
        print("no table calibration: run gr_blocks_ros.tools.table_calibrate first")
        return
    pose, size = record["config"]["table"]["pose"], record["config"]["table"]["size"]
    corner, yaw, table_z = np.array(pose["corner"]), math.radians(pose["yaw_deg"]), float(pose["z"])
    print(f"[table] {record_path}: corner C ({corner[0]:.4f}, {corner[1]:.4f}) m, yaw {pose['yaw_deg']:.2f} deg, "
          f"top z {table_z:.4f} m")
    if args.frames:
        depth = np.load(args.frames[0]).astype(float) / 1000.0
        rgb = cv2.imread(args.frames[1])
        K, D, frame = DEFAULT_K, DEFAULT_D, "kinect_rgb"
    else:
        print(f"[camera] reading {FRAMES} depth images from {NAMESPACE} ...")
        depth, rgb, K, D, frame = read_frames()
    try:
        result, overlay = calibrate(depth, rgb, K, D, layout, corner, yaw, table_z, size)
    except RuntimeError as error:
        print(f"failed: {error}; nothing written")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    view = os.path.join(OUT_DIR, f"overlay_{stamp}.png")
    cv2.imwrite(view, overlay)
    np.save(os.path.join(OUT_DIR, f"depth_{stamp}.npy"), np.round(depth * 1000).astype(np.uint16))
    cv2.imwrite(os.path.join(OUT_DIR, f"rgb_{stamp}.png"), rgb)
    print(f"[overlay] {view}: the table's outline (yellow) and 10 cm grid from the fit, the true tops (red), the blobs "
          "(green): check the table's corners by eye")
    if not args.write:
        print("nothing written (add --write)")
        return
    result.update({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "camera_frame": frame, "table_calibration": record_path,
                   "overlay": view})
    path = write_record("kinect", {"config": {}, "measured": result})
    print(f"written {path}")


if __name__ == "__main__":
    main()

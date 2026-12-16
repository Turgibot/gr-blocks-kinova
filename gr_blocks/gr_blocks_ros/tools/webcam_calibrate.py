"""The webcam's pose in base_link, from stickers at known table positions (no arm moves, no ROS):

    python3 -m gr_blocks_ros.tools.webcam_calibrate [--port 5.1] [--sticker ALONG ACROSS ...] [--image PATH] [--write]

Before: the table calibrated (tools/table_calibrate: corner C, yaw, top z in base_link), the webcam's lens calibrated
(tools/webcam_intrinsics --write, same port and image size), the camera clamped, and flat coloured stickers on the
table at STICKERS (or the --sticker ones): ALONG ACROSS m from C (as table_calibrate --touch-at), the sticker's centre
(its dark dot, if it has one) on the point. Any colour that stands out from the wood; no other small coloured things on
the table (cubes are fine: they are much larger than a sticker).

Steps:
  1. FRAMES images, their per-pixel median (less noise),
  2. the stickers: blobs more saturated than the table (S over the table's median + SAT_ABOVE) of STICKER_AREA px, not
     long (the tape lines) and not at the image's border; each one's point is its dark dot (pixels inside the blob's
     hull darker than DOT_DARK x the sticker) when it has one, else the blob's centre,
  3. which blob is which sticker: every assignment is tried (cv2.solvePnPGeneric, IPPE: both poses of a plane), the
     camera above the table; the smallest reprojection error wins, then cv2.solvePnP refines it (iterative). With only
     4 stickers the fit has 2 numbers to spare: the rms says little; the per-sticker error and the overlay say more,
  4. each sticker's error: its pixel back on the table plane minus its true point (mm), and an overlay (the table's
     outline and 10 cm grid from the fit, the stickers' true points in red, the blobs in green), saved under OUT_DIR
     and opened.
--write: calibration/webcam/<time>.json, {"config": {}, "measured": {"port", "T_base_camera", "K", "D", ...}}.
--image PATH: a saved image in place of the camera.
"""
import argparse
import itertools
import json
import math
import os
import time

import cv2
import numpy as np

from gr_blocks_ros.tools import webcam_view as wv

STICKERS = ((0.10, 0.10), (0.45, 0.10), (0.10, 0.40), (0.35, 0.35))  # (along, across) m from C: the Kinect's LAYOUT
FRAMES = 9
SAT_ABOVE = 35  # a sticker's saturation is this much over the table's median (2026-12-16: table ~25, stickers 70-145)
STICKER_AREA = (40, 3000)  # px (2026-12-16: 125-480 px at 0.5-1 m)
MAX_SIDE_PX = 80  # a blob longer than this is not a sticker (the tape lines, cubes)
BORDER_PX = 5
DOT_DARK = 0.6  # a dot pixel is darker than this x the sticker's median brightness
DOT_MIN_PX = 3
MAX_BLOBS = 9  # more sticker-like blobs than this: too many assignments, the table should be cleared
AMBIGUOUS = 3.0  # the best assignment must be this many times better than the next (else reported)
MAX_ERROR_MM = 3.0  # a sticker's error over this is flagged
OUT_DIR = "/tmp/gr_blocks_logs/webcam"


def find_stickers(bgr):
    """[(point (x, y) px, area px, has_dot)] of the sticker-like blobs (module doc, 2)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    mask = (S > np.median(S) + SAT_ABOVE).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if not (STICKER_AREA[0] <= area <= STICKER_AREA[1]) or max(bw, bh) > MAX_SIDE_PX:
            continue
        if x < BORDER_PX or y < BORDER_PX or x + bw > w - BORDER_PX or y + bh > h - BORDER_PX:
            continue
        blob = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = np.zeros_like(blob)
        cv2.drawContours(hull, [cv2.convexHull(np.vstack(cnts))], -1, 1, -1)
        dark = (hull > 0) & (V < DOT_DARK * np.median(V[blob > 0]))
        ys, xs = np.nonzero(dark)
        if len(xs) >= DOT_MIN_PX:
            found.append(((float(xs.mean()), float(ys.mean())), int(area), True))
        else:
            found.append(((float(cen[i][0]), float(cen[i][1])), int(area), False))
    return found


def truth_points(stickers, corner, yaw, table_z):
    """The stickers' points in base_link (N x 3)."""
    from gr_blocks_ros.tools.table_calibrate import table_xy
    return np.array([[*table_xy(corner, yaw, a, c), table_z] for a, c in stickers], np.float64)


def table_frame(corner, yaw, table_z):
    """T_base_table (4 x 4): origin at C on the top, x along the long side, y = -across (so z is up; the stickers are
    at (along, -across, 0)). solvePnP runs in this frame: IPPE wants the plane at z = 0 (in base_link coordinates it
    gave 187 px, 2026-12-16)."""
    T = np.eye(4)
    T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = [corner[0], corner[1], table_z]
    return T


def local_points(stickers):
    return np.array([[a, -c, 0.0] for a, c in stickers], np.float64)


def match(pixels, obj, K, D):
    """The assignment of blobs to stickers (module doc, 3). Returns (rms px, order: blob index per sticker, rvec, tvec,
    next best rms) or None. pixels: M x 2 (M >= N), obj: N x 3 in the table frame (z = 0, up)."""
    pixels = np.asarray(pixels, np.float64)
    n = len(obj)
    best, second = None, math.inf
    for order in itertools.permutations(range(len(pixels)), n):
        p = pixels[list(order)]
        try:
            _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, p, K, D, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        for rv, tv in zip(rvecs, tvecs):
            R = cv2.Rodrigues(rv)[0]
            if (-R.T @ tv.ravel())[2] <= 0:  # the camera under the table
                continue
            proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
            rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p) ** 2, axis=1))))
            if best is None or rms < best[0]:
                if best is not None and best[1] != order:
                    second = min(second, best[0])
                best = (rms, order, rv, tv)
            elif order != best[1]:
                second = min(second, rms)
    if best is None:
        return None
    rms, order, rv, tv = best
    p = pixels[list(order)]
    ok, rv, tv = cv2.solvePnP(obj, p, K, D, rv.copy(), tv.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p) ** 2, axis=1))))
    return rms, list(order), rv, tv, second


def pose_matrix(rvec, tvec):
    """T_object_camera (4 x 4) from solvePnP's object -> camera rvec, tvec."""
    R = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ np.asarray(tvec, np.float64).ravel()
    return T


def pixel_on_table(px, K, D, T_base_camera, table_z):
    """The base_link point on the plane z = table_z seen at pixel px."""
    ray = cv2.undistortPoints(np.array([[px]], np.float64), K, D).ravel()
    d = T_base_camera[:3, :3] @ np.array([ray[0], ray[1], 1.0])
    o = T_base_camera[:3, 3]
    return o + d * (table_z - o[2]) / d[2]


def project(points, K, D, T_base_camera):
    """base_link points -> pixels (only those in front of the camera)."""
    T = np.linalg.inv(T_base_camera)
    cam = (T[:3, :3] @ np.asarray(points, float).T).T + T[:3, 3]
    cam = cam[cam[:, 2] > 0.05]
    if not len(cam):
        return []
    px, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, D)
    return [tuple(int(round(c)) for c in p) for p in px.reshape(-1, 2)]


def draw_overlay(bgr, K, D, T, corner, yaw, table_z, size, truth, pixels):
    from gr_blocks_ros.tools.table_calibrate import table_xy
    img = bgr.copy()

    def line(a0, c0, a1, c1, color, width=1):
        p = project([(*table_xy(corner, yaw, a0 + (a1 - a0) * f, c0 + (c1 - c0) * f), table_z)
                     for f in np.linspace(0, 1, 40)], K, D, T)
        for q0, q1 in zip(p, p[1:]):
            cv2.line(img, q0, q1, color, width)

    L, W = size
    for a in np.arange(0.1, L - 1e-6, 0.1):
        line(a, 0, a, W, (200, 200, 200))
    for c in np.arange(0.1, W - 1e-6, 0.1):
        line(0, c, L, c, (200, 200, 200))
    for a0, c0, a1, c1 in ((0, 0, L, 0), (L, 0, L, W), (L, W, 0, W), (0, W, 0, 0)):
        line(a0, c0, a1, c1, (0, 255, 255), 2)
    for i, (q, px) in enumerate(zip(project(truth, K, D, T), pixels)):
        cv2.circle(img, q, 8, (0, 0, 255), 2)
        cv2.drawMarker(img, tuple(int(round(v)) for v in px), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, str(i + 1), (q[0] + 10, q[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return img


def newest_intrinsics(folder=None):
    """(path, measured) of the newest webcam_intrinsics record, or (None, None)."""
    from gr_blocks_ros import config
    path = config.calibration_files(folder).get("webcam_intrinsics")
    if path is None:
        return None, None
    with open(path) as f:
        return path, json.load(f)["measured"]


def grab_median(device, frames=FRAMES, timeout=10.0):
    cap = wv.open_camera(device)
    images = []
    t0 = time.monotonic()
    try:
        for _ in range(10):  # the first images after opening can be dark (exposure settling)
            cap.read()
        while len(images) < frames and time.monotonic() - t0 < timeout:
            ok, img = cap.read()
            if ok:
                images.append(img)
    finally:
        cap.release()
    if not images:
        raise RuntimeError("no image from the webcam")
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def calibrate(bgr, K, D, stickers, corner, yaw, table_z, size):
    """Everything from the image to the pose. Returns (result dict, overlay) or raises RuntimeError."""
    blobs = find_stickers(bgr)
    print(f"[stickers] {len(blobs)} found: " + "; ".join(
        f"({p[0]:.0f}, {p[1]:.0f}) {a} px{' dot' if dot else ''}" for p, a, dot in blobs))
    if len(blobs) < len(stickers):
        raise RuntimeError(f"{len(blobs)} stickers seen, {len(stickers)} expected: all in view, not covered?")
    if len(blobs) > MAX_BLOBS:
        raise RuntimeError(f"{len(blobs)} sticker-like blobs: take other small coloured things off the table")
    truth = truth_points(stickers, corner, yaw, table_z)
    found = match([b[0] for b in blobs], local_points(stickers), K, D)
    if found is None:
        raise RuntimeError("no pose puts the camera above the table")
    rms, order, rv, tv, second = found
    if second < AMBIGUOUS * rms:
        print(f"[match] WARNING: the next assignment fits almost as well ({second:.1f} px vs {rms:.1f} px)")
    T = table_frame(corner, yaw, table_z) @ pose_matrix(rv, tv)  # base <- table <- camera
    pixels = [blobs[j][0] for j in order]
    errors = []
    for i, (px, (a, c), true) in enumerate(zip(pixels, stickers, truth)):
        e = pixel_on_table(px, K, D, T, table_z) - true
        errors.append([round(float(e[0]) * 1000, 1), round(float(e[1]) * 1000, 1)])
        flag = f"  <-- over {MAX_ERROR_MM:.0f} mm" if np.linalg.norm(e[:2]) * 1000 > MAX_ERROR_MM else ""
        print(f"[sticker {i + 1}] {a * 1000:.0f} along, {c * 1000:.0f} across: pixel ({px[0]:.0f}, {px[1]:.0f}), "
              f"error ({e[0] * 1000:+.1f}, {e[1] * 1000:+.1f}) mm{flag}")
    cam = T[:3, 3]
    down = math.degrees(math.asin(max(-1.0, min(1.0, -T[2, 2]))))
    print(f"[fit] rms {rms:.2f} px (next assignment {second:.1f} px); the camera at ({cam[0]:.3f}, {cam[1]:.3f}, "
          f"{cam[2]:.3f}) m in base_link, {cam[2] - table_z:.3f} m above the table, looking {down:.0f} deg down")
    overlay = draw_overlay(bgr, K, D, T, corner, yaw, table_z, size, truth, pixels)
    result = {"T_base_camera": [[round(float(v), 6) for v in row] for row in T], "rms_px": round(rms, 3),
              "next_assignment_rms_px": round(second, 2) if math.isfinite(second) else None,
              "stickers": [list(s) for s in stickers], "pixels": [[round(v, 2) for v in p] for p in pixels],
              "sticker_errors_mm": errors}
    return result, overlay


def main(argv=None):
    """Returns the file written (or the overlay without --write), None if it failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", help="the webcam's USB port (default: the lens calibration's)")
    ap.add_argument("--sticker", nargs=2, type=float, action="append", metavar=("ALONG", "ACROSS"),
                    help="a sticker's position, m from C (repeat; default STICKERS)")
    ap.add_argument("--image", help="a saved image in place of the camera")
    ap.add_argument("--write", action="store_true", help="write calibration/webcam/<time>.json")
    args = ap.parse_args(argv)

    from gr_blocks_ros.tools.kinect_calibrate import show_image
    from gr_blocks_ros.tools.table_calibrate import newest_table_record, write_record
    table_path, table = newest_table_record()
    if table is None:
        print("no table calibration: run tools/table_calibrate first")
        return None
    intr_path, intr = newest_intrinsics()
    if intr is None:
        print("no lens calibration: run tools/webcam_intrinsics --write first")
        return None
    port = args.port or intr["port"]
    if port != intr["port"]:
        print(f"the lens calibration is for port {intr['port']}, not {port}")
        return None
    pose, size = table["config"]["table"]["pose"], table["config"]["table"]["size"]
    corner, yaw, table_z = pose["corner"], math.radians(pose["yaw_deg"]), pose["z"]
    K, D = np.array(intr["K"], np.float64), np.array(intr["D"], np.float64)
    stickers = [tuple(s) for s in args.sticker] if args.sticker else list(STICKERS)

    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            print(f"cannot read {args.image}")
            return None
    else:
        cams = wv.list_cameras()
        if port not in cams:
            print(f"no webcam on port {port}")
            return None
        bgr = grab_median(cams[port])
    if [bgr.shape[1], bgr.shape[0]] != list(intr["size"]):
        print(f"the image is {bgr.shape[1]}x{bgr.shape[0]}, the lens calibration {intr['size']}")
        return None
    print(f"[inputs] table {os.path.basename(table_path)}, lens {os.path.basename(intr_path)} "
          f"(rms {intr['rms_px']} px), port {port}")
    try:
        result, overlay = calibrate(bgr, K, D, stickers, corner, yaw, table_z, size)
    except RuntimeError as error:
        print(f"failed: {error}")
        return None
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    cv2.imwrite(os.path.join(OUT_DIR, f"image_{stamp}.png"), bgr)
    overlay_path = os.path.join(OUT_DIR, f"overlay_{stamp}.png")
    cv2.imwrite(overlay_path, overlay)
    print(f"overlay: {overlay_path} (the yellow outline should sit on the table's edges)")
    show_image(overlay_path)
    if not args.write:
        print("not written (no --write)")
        return overlay_path
    result.update({"port": port, "size": intr["size"], "K": intr["K"], "D": intr["D"],
                   "lens_calibration": intr_path, "table_calibration": table_path})
    path = write_record("webcam", {"config": {}, "measured": result})
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()

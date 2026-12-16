"""The cubes on the table seen by the webcam (any colour; no depth): each stack's place, turn and number of cubes.

    python3 -m gr_blocks_ros.tools.webcam_cubes [--image PATH]

Before: tools/webcam_intrinsics and tools/webcam_calibrate written (the lens, the pose), the table calibrated.

Steps:
  1. FRAMES images, their per-pixel median,
  2. the workspace in the image: the table's top from WORKSPACE (along, across m from C; the red line is at 0.667 m
     along), projected with the calibration, and the space above it up to MAX_COUNT cubes (a tall stack's top) where the
     image shows the table top or the floor beside it,
  3. the foreground: pixels whose colour (a, b in CIELAB: not the brightness, so shadows stay wood) is WOOD_DIST or more
     from the wood's median colour over the workspace; on the red tape's strip (RED_LINE) and on the floor beside the
     table also BACK_DIST (L, a, b) from that one's median colour; opened (noise), closed (the letters' strokes), blobs of
     MIN_BLOB_PX or more (the stickers are under 600 px, a cube 8000-12000 px, 2026-12-16),
  4. per blob, the stack that explains it: a box of CUBE_M x CUBE_M x count * CUBE_M standing on the table at (x, y),
     turned yaw; its projected outline (the convex hull of its 8 corners) is compared with the blob (IoU: overlap /
     union). For count = 1 .. MAX_COUNT the best (x, y, yaw) is searched (start: yaw every YAW_STEP_DEG, (x, y) moved until
     the outline's centre is on the blob's; then Nelder-Mead); the count with the best IoU wins. A blob
     whose best IoU is under MIN_IOU is reported (two cubes touching, a hand, something else).
Output (as the Kinect reader, for stack_word): [{"xy" (the foot), "top" (x, y, z of the top face's centre), "yaw" (rad,
a side's direction, in [-45, 45) deg), "count", "iou", "pixel"}] in base_link. An overlay (the fitted boxes on the
image) is saved under OUT_DIR and opened.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np

CUBE_M = 0.045
WORKSPACE = ((0.01, 0.65), (0.01, 0.59))  # (along, across) ranges, m from C: inside the table, short of the red line
TABLE = ((0.0, 1.0), (0.0, 0.6))  # the whole table top (the default; the table calibration's size when known)
RED_LINE = (0.650, 0.685)  # along, m from C: the red tape across the table (measured 0.658-0.675 in the image,
#                           2026-12-16): its own background colour, else it joins a cube near it to the floor
FRAMES = 5
WOOD_DIST = 14.0  # CIELAB a-b distance from the wood (2026-12-16: wood within 4 for 90 %, the cubes' pale faces 20+)
BACK_DIST = 30.0  # L, a, b distance from the floor's / the red tape's colour
MIN_BLOB_PX = 1500
MIN_ON_TABLE = 0.2  # a blob with less of its pixels on the table top is not a stack
MAX_COUNT = 4
YAW_STEP_DEG = 15.0
MIN_IOU = 0.80
OUT_DIR = "/tmp/gr_blocks_logs/webcam"


class Camera:
    """The webcam's calibration: K, D, T_base_camera, and the table (corner C, yaw, top z)."""

    def __init__(self, K, D, T_base_camera, corner, yaw, table_z):
        self.K, self.D = np.asarray(K, np.float64), np.asarray(D, np.float64)
        self.T = np.asarray(T_base_camera, np.float64)
        self.T_inv = np.linalg.inv(self.T)
        self.rvec = cv2.Rodrigues(self.T_inv[:3, :3])[0]
        self.tvec = self.T_inv[:3, 3].copy()
        self.corner, self.yaw, self.z = np.asarray(corner, float), float(yaw), float(table_z)

    @classmethod
    def newest(cls):
        """From the newest webcam and table calibrations (raises RuntimeError if one is missing)."""
        from gr_blocks_ros import config
        from gr_blocks_ros.tools.table_calibrate import newest_table_record
        path = config.calibration_files().get("webcam")
        _, table = newest_table_record()
        if path is None or table is None:
            raise RuntimeError("needs tools/table_calibrate and tools/webcam_calibrate --write first")
        with open(path) as f:
            m = json.load(f)["measured"]
        pose = table["config"]["table"]["pose"]
        cam = cls(m["K"], m["D"], m["T_base_camera"], pose["corner"], math.radians(pose["yaw_deg"]), pose["z"])
        cam.port, cam.size, cam.path = m["port"], tuple(m["size"]), path
        L, W = table["config"]["table"]["size"]
        cam.table = ((0.0, float(L)), (0.0, float(W)))
        return cam

    def project(self, points):
        """base_link points (N x 3) -> pixels (N x 2, float)."""
        px, _ = cv2.projectPoints(np.asarray(points, np.float64).reshape(-1, 3), self.rvec, self.tvec, self.K, self.D)
        return px.reshape(-1, 2)

    def pixel_on_plane(self, px, z):
        """The base_link point at height z seen at pixel px."""
        ray = cv2.undistortPoints(np.array([[px]], np.float64), self.K, self.D).ravel()
        d = self.T[:3, :3] @ np.array([ray[0], ray[1], 1.0])
        o = self.T[:3, 3]
        return o + d * (z - o[2]) / d[2]

    def table_point(self, along, across, h=0.0):
        from gr_blocks_ros.tools.table_calibrate import table_xy
        return np.array([*table_xy(self.corner, self.yaw, along, across), self.z + h])


def workspace_mask(cam, shape, workspace=WORKSPACE, height=0.0):
    """The workspace's pixels (uint8 0/1): the table-top rectangle `workspace`, its edges sampled (they bend in the
    image with the lens); with height > 0, also the space above it up to that height (the rectangle at several heights:
    a tall stack's top is seen beyond the table's far edge)."""
    (a0, a1), (c0, c1) = workspace
    edge = []
    for (p, q) in (((a0, c0), (a1, c0)), ((a1, c0), (a1, c1)), ((a1, c1), (a0, c1)), ((a0, c1), (a0, c0))):
        for f in np.linspace(0, 1, 25, endpoint=False):
            edge.append(cam.table_point(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f))
    mask = np.zeros(shape[:2], np.uint8)
    edge = np.array(edge)
    for h in np.linspace(0.0, height, 1 + int(math.ceil(height / 0.01))):
        cv2.fillPoly(mask, [np.round(cam.project(edge + [0, 0, h])).astype(np.int32)], 1)
    return mask


def foreground(bgr, ws, wood_dist=WOOD_DIST, region=None, table=None, red=None):
    """The pixels that are not background (module doc, 3), inside `region` (default: the workspace mask `ws`). Each
    part against its own background: on the table top (`table`, default everywhere) the wood (a, b distance over
    wood_dist from the median over `ws`); on the red line's strip (`red`) also the tape (L, a, b over BACK_DIST from
    its median); beside the table (in `region`, off `table`: the floor) the floor (L, a, b over BACK_DIST)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = ws > 0
    a0, b0 = np.median(lab[..., 1][inside]), np.median(lab[..., 2][inside])
    region = inside if region is None else region > 0
    on_table = np.ones_like(region) if table is None else table > 0
    fg = (np.hypot(lab[..., 1] - a0, lab[..., 2] - b0) > wood_dist) & region

    def unlike(where):
        """Pixels far (L, a, b) from the median colour of `where` (all True where there is too little of it)."""
        if np.count_nonzero(where) < 50:
            return np.ones_like(where)
        ref = np.median(lab[where], axis=0)
        return np.linalg.norm(lab - ref, axis=2) > BACK_DIST

    if red is not None:
        strip = (red > 0) & on_table & region
        fg &= ~strip | unlike(strip)
    off = region & ~on_table
    fg &= on_table | unlike(off)
    fg = fg.astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def blobs(fg, min_px=MIN_BLOB_PX, base=None, min_base=MIN_ON_TABLE):
    """[(mask of the blob, (x, y, w, h) box)] of the foreground's blobs of min_px or more (holes filled); with `base`
    (the table-top workspace mask), only those with at least min_base of their pixels on it (a stack stands on the
    table; things only above it, beyond the table's edge, are not stacks)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    out = []
    for i in range(1, n):
        if st[i][4] < min_px:
            continue
        m = (lab == i).astype(np.uint8)
        if base is not None and np.count_nonzero(m & base) < min_base * st[i][4]:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        out.append((filled, tuple(int(v) for v in st[i][:4])))
    return out


def box_corners(x, y, yaw, count, z, cube=CUBE_M):
    """The 8 corners (base_link) of a stack of `count` cubes on the plane z, centred at (x, y), a side along yaw."""
    c, s, h = math.cos(yaw) * cube / 2, math.sin(yaw) * cube / 2, count * cube
    xy = [(x + c * i - s * j, y + s * i + c * j) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return np.array([(px, py, z + dz) for dz in (0.0, h) for px, py in xy])


def outline(cam, x, y, yaw, count):
    """The stack's projected outline: the convex hull of its corners' pixels (int32 polygon)."""
    return cv2.convexHull(np.round(cam.project(box_corners(x, y, yaw, count, cam.z))).astype(np.int32))


def iou(cam, params, count, blob, box, pad=40):
    """Overlap / union of the stack's outline and the blob, in the blob's box grown by pad (the outline is cut to it)."""
    x0, y0, w, h = box
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(blob.shape[1], box[0] + w + pad), min(blob.shape[0], box[1] + h + pad)
    poly = outline(cam, params[0], params[1], params[2], count) - np.array([x0, y0], np.int32)
    model = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(model, [poly], 1)
    b = blob[y0:y1, x0:x1]
    union = np.count_nonzero(model | b)
    return np.count_nonzero(model & b) / union if union else 0.0


def centred_start(cam, centre, count, yaw, steps=4):
    """(x, y) that puts the outline's centre (its area's centroid) on the blob's `centre` pixel: start at the centre
    back on the plane at half the stack's height, then move by the remaining pixel offset (back on the same plane)."""
    h = cam.z + count * CUBE_M / 2
    p = cam.pixel_on_plane(centre, h)
    x, y = p[0], p[1]
    for _ in range(steps):
        m = cv2.moments(outline(cam, x, y, yaw, count))
        if m["m00"] <= 0:
            break
        here = cam.pixel_on_plane((m["m10"] / m["m00"], m["m01"] / m["m00"]), h)
        x, y = x + p[0] - here[0], y + p[1] - here[1]
    return x, y


def fit_stack(cam, blob, box, max_count=MAX_COUNT):
    """The stack that explains the blob best (module doc, 4): dict or None."""
    from scipy.optimize import minimize
    ys, xs = np.nonzero(blob)
    centre = (float(xs.mean()), float(ys.mean()))
    best = None
    for count in range(1, max_count + 1):
        starts = [(*centred_start(cam, centre, count, math.radians(a)), math.radians(a))
                  for a in np.arange(-45, 45, YAW_STEP_DEG)]
        x, y, yaw = max(starts, key=lambda p: iou(cam, p, count, blob, box))
        res = minimize(lambda p: -iou(cam, p, count, blob, box), [x, y, yaw], method="Nelder-Mead",
                       options={"initial_simplex": [[x, y, yaw], [x + 0.005, y, yaw], [x, y + 0.005, yaw],
                                                    [x, y, yaw + math.radians(8)]],
                                "xatol": 2e-4, "fatol": 1e-4, "maxiter": 300})
        score = -res.fun
        if best is None or score > best["iou"] + 0.01:  # a taller stack must explain the blob clearly better
            x, y, yaw = res.x
            yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4  # a square: every 90 deg the same
            best = {"xy": np.array([x, y]), "yaw": float(yaw), "count": count, "iou": float(score),
                    "top": np.array([x, y, cam.z + count * CUBE_M]), "foot": np.array([x, y, cam.z]),
                    "pixel": centre}
    return best


def in_workspace(cam, xy, workspace=WORKSPACE):
    from gr_blocks_ros.tools.table_calibrate import corner_difference
    along, across = corner_difference(xy, cam.corner, cam.yaw)
    (a0, a1), (c0, c1) = workspace
    return a0 <= along <= a1 and c0 <= across <= c1


def regions(cam, shape, workspace=WORKSPACE):
    """(the workspace's table top, where a stack can be seen (above the workspace up to MAX_COUNT cubes), the table
    top, the red line's strip) as uint8 masks."""
    ws = workspace_mask(cam, shape, workspace)
    tall = workspace_mask(cam, shape, workspace, height=MAX_COUNT * CUBE_M)
    table_area = getattr(cam, "table", TABLE)
    table = workspace_mask(cam, shape, table_area)
    red = workspace_mask(cam, shape, (RED_LINE, table_area[1]))
    return ws, tall, table, red


def find_stacks(bgr, cam, workspace=WORKSPACE):
    """(stacks [dict as fit_stack's], rejected [(box, best iou)]) in the image (module doc)."""
    ws, tall, table, red = regions(cam, bgr.shape, workspace)
    stacks, rejected = [], []
    for blob, box in blobs(foreground(bgr, ws, region=tall, table=table, red=red), base=ws):
        st = fit_stack(cam, blob, box)
        if st is None or st["iou"] < MIN_IOU:
            rejected.append((box, st["iou"] if st else 0.0))
        elif in_workspace(cam, st["xy"], workspace):
            stacks.append(st)
    return stacks, rejected


def draw_stacks(bgr, cam, stacks, rejected=()):
    img = bgr.copy()
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, st in enumerate(stacks):
        px = np.round(cam.project(box_corners(st["xy"][0], st["xy"][1], st["yaw"], st["count"], cam.z))).astype(int)
        for a, b in edges:
            cv2.line(img, tuple(px[a]), tuple(px[b]), (0, 255, 0), 2)
        top = np.round(cam.project([st["top"]])[0]).astype(int)
        cv2.putText(img, f"{i + 1}: x{st['count']} {st['iou']:.2f}", (top[0] + 12, top[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"{i + 1}: x{st['count']} {st['iou']:.2f}", (top[0] + 12, top[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for (x, y, w, h), score in rejected:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(img, f"? {score:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", help="a saved image in place of the camera")
    args = ap.parse_args(argv)
    from gr_blocks_ros.tools.kinect_calibrate import show_image
    from gr_blocks_ros.tools.table_calibrate import corner_difference
    try:
        cam = Camera.newest()
    except RuntimeError as error:
        print(error)
        return None
    if args.image:
        bgr = cv2.imread(args.image)
    else:
        from gr_blocks_ros.tools import webcam_view as wv
        from gr_blocks_ros.tools.webcam_calibrate import grab_median
        cams = wv.list_cameras()
        if cam.port not in cams:
            print(f"no webcam on port {cam.port}")
            return None
        bgr = grab_median(cams[cam.port], frames=FRAMES)
    t0 = time.monotonic()
    stacks, rejected = find_stacks(bgr, cam)
    print(f"[cubes] {len(stacks)} stack(s) in {time.monotonic() - t0:.2f} s")
    for i, st in enumerate(stacks):
        along, across = corner_difference(st["xy"], cam.corner, cam.yaw)
        print(f"  {i + 1}: {st['count']} cube(s) at {along * 1000:.0f} mm along, {across * 1000:.0f} mm across, "
              f"turned {math.degrees(st['yaw']):+.1f} deg (vs the table {math.degrees(st['yaw'] - cam.yaw):+.1f}), "
              f"fit {st['iou']:.3f}")
    for (x, y, w, h), score in rejected:
        print(f"  ? at pixel ({x + w // 2}, {y + h // 2}): no stack fits (best {score:.2f}): touching cubes, a hand?")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"cubes_{time.strftime('%Y-%m-%d_%H%M%S')}.png")
    cv2.imwrite(path, draw_stacks(bgr, cam, stacks, rejected))
    print(f"overlay: {path}")
    show_image(path)
    return stacks


if __name__ == "__main__":
    main()

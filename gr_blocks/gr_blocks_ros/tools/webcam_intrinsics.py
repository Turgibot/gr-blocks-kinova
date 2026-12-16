"""The webcam's lens (intrinsics K and distortion D) from views of the ChArUco board (tools/charuco_board.py):

    python3 -m gr_blocks_ros.tools.webcam_intrinsics [--port 5.1] [--write]
    python3 -m gr_blocks_ros.tools.webcam_intrinsics --images DIR [--write]    # saved views in place of the camera

Hold the board in front of the clamped camera and move it slowly around the image: near and far, in every part of the
image (the corners too: that is where the distortion shows), tilted up to ~45 deg left/right and up/down. A view is
taken by itself when the board is still (its corners moved under STILL_PX since the last image), at least VIEW_CORNERS
corners are seen, and it differs from every view taken so far (its centre moved NEW_CENTER of the image width, or its
size changed NEW_SIZE, or its tilt NEW_TILT_DEG). The window shows the corners of all views taken (the coverage: fill
the image; the GRID cells still short of corners are outlined red) and the count; after VIEWS views (or q / Esc with MIN_VIEWS or more) the fit runs:
cv2.aruco.calibrateCameraCharuco (5 distortion terms), then views whose error is over DROP_FACTOR x the median are
dropped and the fit is run again. The views are saved under OUT_DIR/<time>/ (for --images later).

--write: calibration/webcam_intrinsics/<time>.json, {"config": {}, "measured": {"port", "size", "K", "D", "rms_px", ...}}.
The focus must not change after this (the webcam has no focus control over UVC: keep it clamped, same distance range).
"""
import argparse
import glob
import math
import os
import time

import cv2
import numpy as np

from gr_blocks_ros.tools import charuco_board as cb
from gr_blocks_ros.tools import webcam_view as wv

VIEWS = 25  # views to take
MIN_VIEWS = 10  # fewer: no fit
VIEW_CORNERS = 8  # of the board's 12 inner corners
STILL_PX = 1.5  # the median corner motion since the last image under this: the board is still (no motion blur)
NEW_CENTER = 0.08  # a new view: its centre this share of the image width from every view's centre, or
NEW_SIZE = 0.25  # its size (sqrt of the corners' hull area) this share different, or
NEW_TILT_DEG = 15.0  # its tilt (the angle between the board's normal and the line of sight) this much different
DROP_FACTOR = 3.0  # a view whose rms is over this x the median is dropped, and the fit run again
MAX_RMS_PX = 1.0  # a fit worse than this is reported as bad (not written)
OUT_DIR = "/tmp/gr_blocks_logs/webcam_intrinsics"
GRID = (8, 5)  # the image split into these cells (across, down): every cell should get corners (the distortion is
#                largest at the edges: 2026-12-16 a fit with empty edges was 50 px uncertain at the corners)
CELL_CORNERS = 3  # a cell with fewer corners than this over all views is drawn red and reported


def view_signature(cc, ci, size, K_guess):
    """(centre px, size px, tilt deg) of a detected board, the tilt from a pose with a guessed K (only to compare
    views). cc: N x 1 x 2 corners, ci: their ids."""
    pts = cc.reshape(-1, 2).astype(np.float32)
    centre = pts.mean(axis=0)
    area = cv2.contourArea(cv2.convexHull(pts))
    tilt = 0.0
    if len(pts) >= 4:
        obj = cb.board().chessboardCorners[ci.ravel()].astype(np.float32)
        ok, rvec, _ = cv2.solvePnP(obj, pts, K_guess, None)
        if ok:
            z = cv2.Rodrigues(rvec)[0][:, 2]  # the board's normal in the camera
            tilt = math.degrees(math.acos(min(1.0, abs(z[2]))))
    return centre, math.sqrt(max(area, 1.0)), tilt


def is_new(sig, taken, width):
    """Whether a view with signature `sig` differs from every view in `taken` (module doc)."""
    c, s, t = sig
    for c2, s2, t2 in taken:
        if (np.linalg.norm(c - c2) < NEW_CENTER * width and abs(s - s2) < NEW_SIZE * max(s, s2)
                and abs(t - t2) < NEW_TILT_DEG):
            return False
    return True


def guess_k(size):
    """A rough K for comparing views (about 70 deg wide), before the fit."""
    w, h = size
    f = w / (2 * math.tan(math.radians(35)))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def empty_cells(views, size, grid=GRID, need=CELL_CORNERS):
    """[(column, row)] of the cells with fewer than `need` corners over all views."""
    counts = np.zeros(grid[::-1], int)
    for cc, _ in views:
        for x, y in cc.reshape(-1, 2):
            c = min(grid[0] - 1, max(0, int(x * grid[0] / size[0])))
            r = min(grid[1] - 1, max(0, int(y * grid[1] / size[1])))
            counts[r, c] += 1
    return [(c, r) for r in range(grid[1]) for c in range(grid[0]) if counts[r, c] < need]


def draw_cells(img, cells, grid=GRID):
    """Red outlines on the cells still to fill."""
    h, w = img.shape[:2]
    for c, r in cells:
        x0, y0 = c * w // grid[0], r * h // grid[1]
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + w // grid[0] - 3, y0 + h // grid[1] - 3), (0, 0, 255), 3)
    return img


def fit(views, size):
    """views: [(cc, ci)]. Returns (rms px, K, D, per-view rms px) from cv2.aruco.calibrateCameraCharuco."""
    board = cb.board()
    flags = 0
    rms, K, D, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        [v[0] for v in views], [v[1] for v in views], board, size, None, None, flags=flags)
    per = []
    for (cc, ci), r, t in zip(views, rvecs, tvecs):
        proj, _ = cv2.projectPoints(board.chessboardCorners[ci.ravel()], r, t, K, D)
        per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - cc.reshape(-1, 2)) ** 2, axis=1)))))
    return float(rms), K, D.ravel(), per


def fit_with_drop(views, size):
    """The fit, then again without views over DROP_FACTOR x the median rms. Returns (rms, K, D, per, kept indices)."""
    rms, K, D, per = fit(views, size)
    keep = [i for i, e in enumerate(per) if e <= DROP_FACTOR * float(np.median(per))]
    if len(keep) < len(views) and len(keep) >= MIN_VIEWS:
        rms, K, D, per = fit([views[i] for i in keep], size)
        return rms, K, D, per, keep
    return rms, K, D, per, list(range(len(views)))


def detect_views(images):
    """[(cc, ci)] from images with at least VIEW_CORNERS corners."""
    views = []
    for img in images:
        cc, ci = cb.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
        if cc is not None and len(cc) >= VIEW_CORNERS:
            views.append((cc, ci))
    return views


def take_views(port, device):
    """The live capture (module doc). Returns (views [(cc, ci)], images, size) or None if quit early."""
    cap = wv.open_camera(device)
    taken, sigs, images = [], [], []
    prev = None
    coverage = None
    window = f"webcam {port}: board views (q = fit now)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while len(taken) < VIEWS:
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            if coverage is None:
                coverage = np.zeros_like(img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cc, ci = cb.detect(gray)
            shown = img.copy()
            status = "board not seen"
            if cc is not None and len(cc) >= VIEW_CORNERS:
                pts = {int(i): p for i, p in zip(ci.ravel(), cc.reshape(-1, 2))}
                still = False
                if prev is not None:
                    common = [i for i in pts if i in prev]
                    if len(common) >= VIEW_CORNERS:
                        still = float(np.median([np.linalg.norm(pts[i] - prev[i]) for i in common])) < STILL_PX
                prev = pts
                sig = view_signature(cc, ci, (w, h), guess_k((w, h)))
                new = is_new(sig, sigs, w)
                status = f"{len(cc)} corners, tilt {sig[2]:.0f} deg" + ("" if still else ", hold still") + \
                    ("" if new else ", move it somewhere new")
                if still and new:
                    taken.append((cc, ci))
                    sigs.append(sig)
                    images.append(img.copy())
                    for p in cc.reshape(-1, 2):
                        cv2.circle(coverage, tuple(int(v) for v in p), 6, (0, 255, 0), -1)
                    print(f"view {len(taken)}/{VIEWS}: {len(cc)} corners, centre ({sig[0][0]:.0f}, {sig[0][1]:.0f}), "
                          f"tilt {sig[2]:.0f} deg")
                cv2.aruco.drawDetectedCornersCharuco(shown, cc, ci, (0, 0, 255))
            else:
                prev = None
            shown = cv2.addWeighted(shown, 1.0, coverage, 0.6, 0)
            empty = empty_cells(taken, (w, h))
            draw_cells(shown, empty)
            wv.draw_aim(shown, f"views {len(taken)}/{VIEWS}, {len(empty)} red cells: {status}")
            cv2.imshow(window, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return taken, images, (w, h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", help="the webcam's USB port (default: the only webcam)")
    ap.add_argument("--images", help="a folder of saved views (*.png) in place of the camera")
    ap.add_argument("--write", action="store_true", help="write calibration/webcam_intrinsics/<time>.json")
    args = ap.parse_args(argv)

    port = args.port
    if args.images:
        images = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(args.images, "*.png")))]
        if not images:
            print(f"no *.png in {args.images}")
            return None
        size = (images[0].shape[1], images[0].shape[0])
        views = detect_views(images)
        print(f"{len(views)} of {len(images)} images have {VIEW_CORNERS} or more corners")
    else:
        cams = wv.list_cameras()
        if port is None:
            if len(cams) != 1:
                print(f"{len(cams)} webcams found ({', '.join(cams) or 'none'}): give --port")
                return None
            port = next(iter(cams))
        if port not in cams:
            print(f"no webcam on port {port}")
            return None
        views, images, size = take_views(port, cams[port])
        if images:
            folder = os.path.join(OUT_DIR, time.strftime("%Y-%m-%d_%H%M%S"))
            os.makedirs(folder, exist_ok=True)
            for i, img in enumerate(images):
                cv2.imwrite(os.path.join(folder, f"view_{i:02d}.png"), img)
            print(f"views saved in {folder}")

    if len(views) < MIN_VIEWS:
        print(f"{len(views)} views: at least {MIN_VIEWS} are needed")
        return None
    empty = empty_cells(views, size)
    if empty:
        print(f"{len(empty)} of {GRID[0] * GRID[1]} image cells have under {CELL_CORNERS} corners "
              f"(column, row from the top left: {empty}): the distortion there is a guess")
    rms, K, D, per, keep = fit_with_drop(views, size)
    if len(keep) < len(views):
        print(f"dropped {len(views) - len(keep)} view(s) with rms over {DROP_FACTOR:.0f} x the median")
    print(f"[fit] {len(keep)} views, rms {rms:.3f} px (per view {min(per):.2f}-{max(per):.2f} px)")
    print(f"[fit] fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} px; "
          f"D {', '.join(f'{v:+.4f}' for v in D)}")
    print(f"[fit] field of view {math.degrees(2 * math.atan(size[0] / 2 / K[0, 0])):.1f} x "
          f"{math.degrees(2 * math.atan(size[1] / 2 / K[1, 1])):.1f} deg")
    if rms > MAX_RMS_PX:
        print(f"rms over {MAX_RMS_PX} px: not written (blurred views? the board not flat?)")
        return None
    if not args.write:
        print("not written (no --write)")
        return K, D
    from gr_blocks_ros.tools.table_calibrate import write_record
    path = write_record("webcam_intrinsics", {"config": {}, "measured": {
        "port": port, "size": list(size), "K": [[round(float(v), 4) for v in row] for row in K],
        "D": [round(float(v), 6) for v in D], "rms_px": round(rms, 4), "views": len(keep),
        "per_view_rms_px": [round(e, 3) for e in per]}})
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()

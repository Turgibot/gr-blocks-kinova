"""The ChArUco board used for the camera calibrations (Kinect intrinsics, Kinect-to-arm hand-eye), and its printable PDF:

    python3 -m gr_blocks_ros.tools.charuco_board [--out PATH.pdf]

4 x 5 squares of 50 mm with 37 mm markers from DICT_4X4_50, on one A4 page: big markers so the Kinect (640 x 480) still
reads them at 1-1.5 m. Print at 100 % ("actual size", no "fit to page"), measure a square with a ruler and give the
measured size to the calibration if it is not 50.0 mm. Glue the print flat on a rigid plate. OpenCV 4.6 (the system
python3-opencv) API: cv2.aruco.CharucoBoard_create.

Board frame (OpenCV's, checked in test/test_table_calibrate.py): origin at the outer top-left corner of the squares as
printed, x to the right along the page (SQUARES_X squares), y down the page (SQUARES_Y squares), z into the page. On the
page the squares start PAGE_MARGIN_MM from the page's left and top edges.
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SQUARES_X, SQUARES_Y = 4, 5  # squares across and down the page
SQUARE_M, MARKER_M = 0.050, 0.037  # edge of a chessboard square and of an ArUco marker, m
DICTIONARY = cv2.aruco.DICT_4X4_50
DEFAULT_OUT = "charuco_4x5_50mm_A4.pdf"

PAGE_MM = (210.0, 297.0)  # A4 portrait
DPI = 600
TOP_MM = 12.0  # the squares start this far below the page's top edge
PAGE_MARGIN_MM = ((PAGE_MM[0] - SQUARES_X * SQUARE_M * 1000) / 2, TOP_MM)  # (left, top): page edge to the squares
MIN_CORNERS = 6  # fewer ChArUco corners than this: no pose


def board(square_m=SQUARE_M, marker_m=MARKER_M):
    """The cv2.aruco board (lengths in m, so poses come out in m)."""
    return cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, square_m, marker_m,
                                         cv2.aruco.getPredefinedDictionary(DICTIONARY))


def px(mm):
    return int(round(mm * DPI / 25.4))


def page():
    """The A4 page at DPI: the board centred, a 100 mm scale bar and a label under it."""
    w_mm, h_mm = SQUARES_X * SQUARE_M * 1000, SQUARES_Y * SQUARE_M * 1000
    img = board().draw((px(w_mm), px(h_mm)), marginSize=0, borderBits=1)
    sheet = Image.new("L", (px(PAGE_MM[0]), px(PAGE_MM[1])), 255)
    top_mm = TOP_MM
    sheet.paste(Image.fromarray(img), (px((PAGE_MM[0] - w_mm) / 2), px(top_mm)))
    d = ImageDraw.Draw(sheet)
    y = px(top_mm + h_mm + 8)  # 100 mm scale bar under the board
    x0 = px((PAGE_MM[0] - 100) / 2)
    d.rectangle([x0, y, x0 + px(100), y + px(2)], fill=0)
    for t in range(0, 101, 10):
        d.rectangle([x0 + px(t) - 2, y - px(3 if t % 50 == 0 else 1.5), x0 + px(t) + 2, y], fill=0)
    font = ImageFont.load_default(size=px(3.2))
    text = (f"ChArUco {SQUARES_X}x{SQUARES_Y}, square {SQUARE_M * 1000:.0f} mm, marker {MARKER_M * 1000:.0f} mm, "
            f"DICT_4X4_50.  Scale bar = 100 mm: print at 100 %, check it with a ruler.")
    d.text((px(PAGE_MM[0] / 2), y + px(6)), text, fill=0, font=font, anchor="ma")
    return sheet


def detect(gray, the_board=None):
    """(charuco corners N x 1 x 2, their ids N x 1) found in a grayscale image, or (None, None)."""
    the_board = the_board or board()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, the_board.dictionary)
    if ids is None or len(ids) == 0:
        return None, None
    n, cc, ci = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, the_board)
    return (cc, ci) if n else (None, None)


def pose(gray, K, D, the_board=None):
    """The board's pose in the camera: (4 x 4 T_camera_board in m, corners used, RMS reprojection error in px), or None
    when fewer than MIN_CORNERS corners are seen."""
    the_board = the_board or board()
    cc, ci = detect(gray, the_board)
    if cc is None or len(cc) < MIN_CORNERS:
        return None
    K, D = np.asarray(K, float).reshape(3, 3), np.asarray(D, float).ravel()
    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(cc, ci, the_board, K, D, None, None)
    if not ok:
        return None
    obj = the_board.chessboardCorners[ci.ravel()]
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - cc.reshape(-1, 2)) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, len(cc), rms


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"PDF path (default {DEFAULT_OUT})")
    args = ap.parse_args()
    page().save(args.out, "PDF", resolution=DPI)
    print(f"wrote {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

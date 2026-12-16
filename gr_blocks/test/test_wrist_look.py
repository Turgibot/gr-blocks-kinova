"""gr_blocks_ros.tools.wrist_look: the face found in a synthetic wrist image, back on the plane:
python3 -m pytest gr_blocks/test/test_wrist_look.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.tools import wrist_look as WL  # noqa: E402

K = (1297.7, 1298.6, 620.9, 238.3)


def looking_down(cam, yaw):
    """T_base_cam of an optical frame at `cam` looking straight down (z = -z base), its x turned by yaw."""
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = cam
    return T


def test_pixel_and_project_are_inverse():
    T = looking_down([0.3, -0.2, 0.25], 0.4)
    p = np.array([0.32, -0.17, -0.015])
    assert np.allclose(WL.pixel_on_plane(WL.project(p, K, T), K, T, p[2]), p, atol=1e-9)


def test_a_drawn_face_is_found_where_it_is():
    import cv2
    T = looking_down([0.40, -0.25, 0.26], 0.3)
    centre, yaw, half, z = np.array([0.405, -0.243]), math.radians(20), 0.0225, -0.015
    corners = [centre + half * np.array([math.cos(yaw + a) - math.sin(yaw + a), math.sin(yaw + a) + math.cos(yaw + a)])
               for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
    px = np.array([WL.project(np.array([*c, z]), K, T) for c in corners])
    img = np.full((720, 1280, 3), (90, 140, 200), np.uint8)  # wood-ish
    cv2.fillPoly(img, [np.round(px).astype(np.int32)], (200, 150, 90))  # the cube's blue
    rect, box, _ = WL.find_face(img, (640, 360))
    c, sides, found_yaw = WL.face_on_plane(box, K, T, z)
    assert np.linalg.norm(c[:2] - centre) < 0.0005
    assert all(abs(s - 0.045) < 0.001 for s in sides)
    assert abs((found_yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4) < math.radians(1)


def test_the_wrist_calibration_shifts_the_image_centre():
    rec = {"measured": {"shift_px": [-3.0, 75.0]}}
    k = [1297.7, 0, 620.9, 0, 1298.6, 238.3, 0, 0, 1]
    assert WL.wrist_intrinsics(k) == (1297.7, 1298.6, 620.9, 238.3)
    assert np.allclose(WL.wrist_intrinsics(k, rec), (1297.7, 1298.6, 617.9, 313.3))


def test_shift_mm():
    from gr_blocks_ros.tools.wrist_calibrate import shift_mm
    assert abs(shift_mm((0, 129.8), 1298.0, 0.28) - 28.0) < 0.01


def _image_msg(bgr):
    from types import SimpleNamespace
    h, w = bgr.shape[:2]
    return SimpleNamespace(data=bgr[..., ::-1].tobytes(), height=h, width=w, step=w * 3, encoding="rgb8")


def test_read_face_finds_the_cube_and_rejects_a_far_one(monkeypatch):
    import time
    import threading
    import cv2
    from gr_blocks_ros.tools import table_calibrate
    T = looking_down([0.40, -0.25, 0.26], 0.3)
    monkeypatch.setattr(table_calibrate, "camera_pose", lambda arm, frame: T)
    centre, yaw, half, z = np.array([0.406, -0.247]), math.radians(40), 0.0225, -0.015
    corners = [centre + half * np.array([math.cos(yaw + a) - math.sin(yaw + a), math.sin(yaw + a) + math.cos(yaw + a)])
               for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
    px = np.array([WL.project(np.array([*c, z]), K, T) for c in corners])
    img = np.full((720, 1280, 3), (90, 140, 200), np.uint8)
    cv2.fillPoly(img, [np.round(px).astype(np.int32)], (200, 150, 90))
    images = []
    stop = threading.Event()

    def feed():
        while not stop.is_set():
            images.append((time.monotonic(), _image_msg(img)))
            time.sleep(0.02)
    th = threading.Thread(target=feed, daemon=True)
    th.start()
    try:
        xy, found_yaw = WL.read_face(None, images, K, "cam", (0.40, -0.25), z, math.radians(-44), settle=0.0)
        assert np.linalg.norm(xy - centre) < 0.0005
        assert abs(found_yaw - (yaw - math.pi / 2)) < math.radians(1)  # folded near the guess (-44 deg)
        assert WL.read_face(None, images, K, "cam", (0.44, -0.25), z, 0.0, settle=0.0) is None  # 35 mm away
    finally:
        stop.set()

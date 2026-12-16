import math

import cv2
import numpy as np

from gr_blocks_ros.tools import webcam_calibrate as wc

K = np.array([[1300.0, 0, 640.0], [0, 1300.0, 360.0], [0, 0, 1]])
D = np.zeros(5)
CORNER, YAW, TABLE_Z = (0.17, -0.065), math.radians(-1.9), -0.06


def camera_pose():
    """A camera like the real one: beside the table, ~0.45 m above it, looking down at the stickers."""
    eye = np.array([-0.12, -0.69, 0.38])
    target = np.array([0.45, -0.30, TABLE_Z])
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


def synthetic_image(T, stickers=wc.STICKERS, dot=True):
    img = np.full((720, 1280, 3), (150, 185, 205), np.uint8)  # beige wood (BGR)
    truth = wc.truth_points(stickers, CORNER, YAW, TABLE_Z)
    for i, q in enumerate(wc.project(truth, K, D, T)):
        color = (60, 60, 200) if i % 2 else (90, 230, 240)
        cv2.circle(img, q, 9, color, -1)
        if dot:
            cv2.circle(img, (q[0] + 0, q[1]), 2, (20, 20, 20), -1)
    return img, truth


def test_find_stickers_with_dots():
    img, _ = synthetic_image(camera_pose())
    found = wc.find_stickers(img)
    assert len(found) == 4 and all(d for _, _, d in found)


def test_calibrate_recovers_pose():
    T = camera_pose()
    img, _ = synthetic_image(T)
    result, overlay = wc.calibrate(img, K, D, list(wc.STICKERS), CORNER, YAW, TABLE_Z, (1.0, 0.6))
    T_fit = np.array(result["T_base_camera"])
    assert np.linalg.norm(T_fit[:3, 3] - T[:3, 3]) < 0.005
    assert max(abs(v) for e in result["sticker_errors_mm"] for v in e) < 1.0
    assert result["rms_px"] < 1.0 and overlay.shape == img.shape


def test_pixel_on_table_inverts_project():
    T = camera_pose()
    p = np.array([0.4, -0.3, TABLE_Z])
    q = wc.project([p], K, D, T)[0]
    back = wc.pixel_on_table(q, K, D, T, TABLE_Z)
    assert np.linalg.norm(back - p) < 0.002  # the pixel is rounded


def test_table_frame_matches_table_xy():
    from gr_blocks_ros.tools.table_calibrate import table_xy
    T = wc.table_frame(CORNER, YAW, TABLE_Z)
    for a, c in wc.STICKERS:
        local = np.array([a, -c, 0, 1.0])
        assert np.allclose((T @ local)[:2], table_xy(CORNER, YAW, a, c))

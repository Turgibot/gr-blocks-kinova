import math

import cv2
import numpy as np

from gr_blocks_ros.tools import charuco_board as cb
from gr_blocks_ros.tools import webcam_intrinsics as wi

SIZE = (1280, 720)
K_TRUE = np.array([[900.0, 0, 650.0], [0, 905.0, 350.0], [0, 0, 1]])
D_TRUE = np.array([0.08, -0.15, 0.001, -0.002, 0.05])


def synthetic_views(n=20, noise_px=0.1, seed=1):
    """Board corners projected with K_TRUE, D_TRUE from n poses around the image, with pixel noise."""
    rng = np.random.default_rng(seed)
    obj = cb.board().chessboardCorners.astype(np.float64)
    centre = obj.mean(axis=0)
    views = []
    while len(views) < n:
        rvec = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4)])
        R = cv2.Rodrigues(rvec)[0]
        t = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), rng.uniform(0.45, 0.9)]) - R @ centre
        px, _ = cv2.projectPoints(obj, rvec, t, K_TRUE, D_TRUE)
        px = px.reshape(-1, 2) + rng.normal(0, noise_px, (len(obj), 2))
        inside = (px[:, 0] > 0) & (px[:, 0] < SIZE[0]) & (px[:, 1] > 0) & (px[:, 1] < SIZE[1])
        if inside.sum() >= wi.VIEW_CORNERS:
            ids = np.nonzero(inside)[0].reshape(-1, 1).astype(np.int32)
            views.append((px[inside].reshape(-1, 1, 2).astype(np.float32), ids))
    return views


def test_fit_recovers_lens():
    rms, K, D, per, keep = wi.fit_with_drop(synthetic_views(), SIZE)
    assert rms < 0.3
    assert abs(K[0, 0] - 900) < 10 and abs(K[1, 1] - 905) < 10
    assert abs(K[0, 2] - 650) < 10 and abs(K[1, 2] - 350) < 10


def test_bad_view_dropped():
    views = synthetic_views()
    cc, ci = views[3]
    views[3] = (cc + np.float32(np.random.default_rng(5).normal(0, 8, cc.shape)), ci)  # a blurred / wrong view
    rms, K, D, per, keep = wi.fit_with_drop(views, SIZE)
    assert 3 not in keep and rms < 0.5


def test_is_new():
    sig = (np.array([640.0, 360.0]), 200.0, 10.0)
    assert not wi.is_new((np.array([650.0, 365.0]), 210.0, 12.0), [sig], 1280)
    assert wi.is_new((np.array([900.0, 360.0]), 200.0, 10.0), [sig], 1280)  # moved
    assert wi.is_new((np.array([640.0, 360.0]), 300.0, 10.0), [sig], 1280)  # nearer
    assert wi.is_new((np.array([640.0, 360.0]), 200.0, 30.0), [sig], 1280)  # tilted
    assert wi.is_new(sig, [], 1280)


def test_signature_tilt():
    views = synthetic_views(n=1)
    c, s, t = wi.view_signature(*views[0], SIZE, wi.guess_k(SIZE))
    assert 0 <= t < 90 and s > 10 and 0 < c[0] < SIZE[0]


def test_detect_views_on_a_rendered_board():
    img = cb.board().draw((400, 500), marginSize=20, borderBits=1)
    canvas = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
    canvas[100:600, 400:800] = img
    blank = np.full_like(canvas, 255)
    views = wi.detect_views([cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), blank])
    assert len(views) == 1 and len(views[0][0]) == 12
    assert math.isfinite(float(views[0][0].mean()))


def test_empty_cells():
    cc = np.array([[[10.0, 10.0]], [[20.0, 15.0]], [[30.0, 12.0]], [[1270.0, 710.0]]], np.float32)
    empty = wi.empty_cells([(cc, None)], SIZE)
    assert (0, 0) not in empty and (7, 4) in empty and len(empty) == 39

"""gr_blocks_ros.tools.kinect_calibrate on synthetic depth images (a ray-cast table with cubes, seen from a known pose):
python3 -m pytest gr_blocks/test/test_kinect_calibrate.py"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.tools import kinect_calibrate as K  # noqa: E402
from gr_blocks_ros.tools.table_calibrate import table_xy  # noqa: E402

CORNER, YAW, TABLE_Z, SIZE = np.array([0.1691, -0.0664]), math.radians(-2.213), -0.068, (1.0, 0.6)
NO_DIST = (0.0, 0.0, 0.0, 0.0, 0.0)


def look_at(position, target):
    """(R cam->base, position): camera z toward the target, y down."""
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]), np.asarray(position, float)


TABLE_BGR, CUBE_BGR, ROOM_BGR = (60, 110, 200), (200, 150, 90), (180, 180, 180)  # brown table, blue cubes, grey room


def render(R, c, layout, scale=1.0, noise_m=0.0, seed=1, smear_px=0):
    """(depth m, BGR image) of the table (no depth outside it) and the layout's cubes, from the camera (R, c), no lens
    distortion. The camera reports depth * scale (its scale error). smear_px: like the Kinect, the depth of the pixels
    this close outside a cube's outline is half way to the cube's (its edges smear into what lies behind)."""
    import cv2
    rays = K.pixel_rays(K.DEFAULT_K, NO_DIST, (480, 640))
    d = rays @ R.T  # base-frame directions, camera depth = t
    u = np.array([math.cos(YAW), math.sin(YAW), 0.0])
    v = np.array([math.sin(YAW), -math.cos(YAW), 0.0])
    o = c - np.array([*CORNER, 0.0])
    oa, oc, oz = o @ u, o @ v, o[2]
    da, dc, dz = d @ u, d @ v, d[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (TABLE_Z - oz) / dz
        a, cc = oa + t * da, oc + t * dc
        depth = np.where((t > 0) & (a >= 0) & (a <= SIZE[0]) & (cc >= 0) & (cc <= SIZE[1]), t, np.inf)
        on_table = np.isfinite(depth)
        cube = np.zeros(depth.shape, bool)
        h = K.CUBE_M / 2
        for along, across, count in layout:
            lo = np.array([along - h, across - h, TABLE_Z])
            hi = np.array([along + h, across + h, TABLE_Z + count * K.CUBE_M])
            tmin, tmax = np.full(da.shape, -np.inf), np.full(da.shape, np.inf)
            for oo, dd, l, hh in ((oa, da, lo[0], hi[0]), (oc, dc, lo[1], hi[1]), (oz, dz, lo[2], hi[2])):
                t1, t2 = (l - oo) / dd, (hh - oo) / dd
                tmin, tmax = np.maximum(tmin, np.minimum(t1, t2)), np.minimum(tmax, np.maximum(t1, t2))
            hit = (tmax >= tmin) & (tmin > 0)
            cube |= hit & (tmin < depth)
            depth = np.where(hit & (tmin < depth), tmin, depth)
    rgb = np.full(depth.shape + (3,), ROOM_BGR, np.uint8)
    rgb[on_table] = TABLE_BGR
    rgb[cube] = CUBE_BGR
    depth = np.where(np.isfinite(depth), depth * scale, 0.0)
    if smear_px:
        nearest = cv2.erode(np.where(cube, depth, 100.0).astype(np.float32), np.ones((2 * smear_px + 1,) * 2, np.uint8))
        ring = ~cube & (nearest < 50) & (depth > 0)
        depth = np.where(ring, (depth + nearest) / 2, depth)
    if noise_m:
        depth = np.where(depth > 0, depth + np.random.default_rng(seed).normal(0, noise_m, depth.shape), 0.0)
    return depth, rgb


def camera_like_the_real_one():
    """Low at the table's far end, looking back toward C (as on 2026-12-15: ~0.36 m above, 60 deg from straight down)."""
    pos = np.array([*table_xy(CORNER, YAW, 0.75, 0.85), TABLE_Z + 0.36])
    target = np.array([*table_xy(CORNER, YAW, 0.25, 0.25), TABLE_Z])
    return look_at(pos, target)


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(8, 3))
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R *= np.sign(np.linalg.det(R))
    dst = 0.96 * (R @ src.T).T + [0.1, -0.2, 0.3]
    s, R2, t = K.umeyama(src, dst)
    assert s == pytest.approx(0.96) and np.allclose(R2, R) and np.allclose(t, [0.1, -0.2, 0.3])


def test_truth_points_are_on_the_table():
    (top, foot), = K.truth_points([(0.30, 0.30, 2)], CORNER, YAW, TABLE_Z)
    assert np.allclose(top[:2], table_xy(CORNER, YAW, 0.30, 0.30)) and foot[2] == TABLE_Z
    assert top[2] == pytest.approx(TABLE_Z + 2 * K.CUBE_M)


@pytest.mark.parametrize("scale, smear_px", [(1.0, 0), (1.037, 0), (1.0, 3), (1.037, 3)])
def test_calibrate_finds_the_camera(scale, smear_px):
    R, c = camera_like_the_real_one()
    layout = list(K.LAYOUT)
    depth, rgb = render(R, c, layout, scale=scale, noise_m=0.001, smear_px=smear_px)
    result, overlay = K.calibrate(depth, rgb, K.DEFAULT_K, NO_DIST, layout,
                                  CORNER, YAW, TABLE_Z, SIZE)
    T = np.array(result["T_base_camera"])
    assert result["scale"] == pytest.approx(1 / scale, abs=0.01)
    assert np.linalg.norm(T[:3, 3] - c) < 0.01  # the camera's position, within 1 cm
    assert math.degrees(math.acos(min(1.0, (np.trace(T[:3, :3].T @ R) - 1) / 2))) < 1.0  # its orientation, within 1 deg
    assert max(np.linalg.norm(e) for e in result["cube_errors_mm"]) < 4.0
    assert overlay.shape == (480, 640, 3) and overlay.any()  # the outline was drawn


def test_calibrate_refuses_a_missing_cube():
    R, c = camera_like_the_real_one()
    depth, rgb = render(R, c, list(K.LAYOUT)[:3])  # the stack is not there
    with pytest.raises(RuntimeError):
        K.calibrate(depth, rgb, K.DEFAULT_K, NO_DIST, list(K.LAYOUT), CORNER, YAW,
                    TABLE_Z, SIZE)


def test_stack_centres_survive_the_depth_smear():
    """The centres within 3 mm with 3 px of smear and 2 mm noise (the depth footprints alone were off by 5-15 mm)."""
    R, c = camera_like_the_real_one()
    depth, rgb = render(R, c, list(K.LAYOUT), noise_m=0.002, smear_px=3)
    rays = K.pixel_rays(K.DEFAULT_K, NO_DIST, depth.shape)
    P = K.depth_points(depth, rays)
    n, d = K.fit_plane(P, depth > 0)
    stacks = K.find_stacks(P, depth > 0, n, d, rgb, rays)
    truth = K.truth_points(K.LAYOUT, CORNER, YAW, TABLE_Z)
    assert len(stacks) == len(truth)
    for top, _ in truth:
        st = min(stacks, key=lambda s: np.linalg.norm(R @ s["top"] + c - top))
        assert np.linalg.norm(R @ st["top"] + c - top) < 0.003
        assert st["count"] == round((top[2] - TABLE_Z) / K.CUBE_M)


def test_a_small_blue_spot_is_not_a_cube():
    """A thing on the table with only a small blue patch (2026-12-15: a roll of tape) is left out."""
    import cv2
    R, c = camera_like_the_real_one()
    depth, rgb = render(R, c, [(0.20, 0.20, 1), (0.40, 0.30, 1)])  # the second box's colour then mostly removed
    rays = K.pixel_rays(K.DEFAULT_K, NO_DIST, depth.shape)
    P = K.depth_points(depth, rays)
    n, d = K.fit_plane(P, depth > 0)
    before = len(K.find_stacks(P, depth > 0, n, d, rgb, rays))
    blue = np.all(rgb == CUBE_BGR, axis=2)
    ys, xs = np.nonzero(blue)
    # keep the first cube blue; paint the other one like a roll of tape, but for a 3 x 3 px blue spot
    lab = cv2.connectedComponents(blue.astype(np.uint8))[1]
    keep = lab[ys[0], xs[0]]
    other = blue & (lab != keep)
    rgb[other] = (40, 200, 230)
    oy, ox = np.argwhere(other)[len(np.argwhere(other)) // 2]
    rgb[oy - 1:oy + 2, ox - 1:ox + 2] = CUBE_BGR
    after = K.find_stacks(P, depth > 0, n, d, rgb, rays)
    assert before == 2 and len(after) == 1

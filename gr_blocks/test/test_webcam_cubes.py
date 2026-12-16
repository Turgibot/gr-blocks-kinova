import math

import cv2
import numpy as np

from gr_blocks_ros.tools import webcam_cubes as wcu

K = np.array([[1340.0, 0, 650.0], [0, 1340.0, 365.0], [0, 0, 1]])
D = np.zeros(5)
CORNER, YAW, TABLE_Z = (0.17, -0.065), math.radians(-1.9), -0.06
WOOD = (150, 185, 205)  # BGR


def camera():
    eye = np.array([-0.126, -0.684, 0.374])
    target = np.array([0.45, -0.30, TABLE_Z])
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = eye
    return wcu.Camera(K, D, T, CORNER, YAW, TABLE_Z)


def render(cam, stacks, color=(230, 160, 40)):
    """A wood image with each (along, across, yaw deg, count) stack drawn as its projected faces (the far faces first,
    each face a bit darker or lighter, as lit)."""
    img = np.full((720, 1280, 3), WOOD, np.uint8)
    eye = cam.T[:3, 3]
    for along, across, yaw_deg, count in stacks:
        p = cam.table_point(along, across)
        c = wcu.box_corners(p[0], p[1], cam.yaw + math.radians(yaw_deg), count, cam.z)
        faces = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        faces.sort(key=lambda f: -np.linalg.norm(c[list(f)].mean(axis=0) - eye))
        for k, f in enumerate(faces):
            shade = np.clip(np.array(color) * (0.7 + 0.1 * k), 0, 255)
            cv2.fillPoly(img, [np.round(cam.project(c[list(f)])).astype(np.int32)], tuple(int(v) for v in shade))
    return img


def test_box_corners_square():
    c = wcu.box_corners(0.3, -0.2, 0.3, 2, -0.06)
    assert np.allclose(np.linalg.norm(c[0] - c[1]), wcu.CUBE_M)
    assert np.allclose(c[4:, 2] - c[:4, 2], 2 * wcu.CUBE_M)
    assert np.allclose(c[:4, :2].mean(axis=0), (0.3, -0.2))


def test_single_cubes_found():
    cam = camera()
    truth = [(0.15, 0.20, -20, 1), (0.45, 0.37, 25, 1), (0.30, 0.45, 5, 1)]
    stacks, rejected = wcu.find_stacks(render(cam, truth), cam)
    assert len(stacks) == 3 and not rejected
    for along, across, yaw_deg, count in truth:
        p = cam.table_point(along, across)
        st = min(stacks, key=lambda s: np.linalg.norm(s["xy"] - p[:2]))
        assert np.linalg.norm(st["xy"] - p[:2]) < 0.002
        assert st["count"] == 1
        d = (st["yaw"] - cam.yaw - math.radians(yaw_deg) + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert abs(math.degrees(d)) < 2.0


def test_stack_counts():
    cam = camera()
    truth = [(0.20, 0.25, 10, 2), (0.45, 0.20, -30, 3)]
    stacks, _ = wcu.find_stacks(render(cam, truth), cam)
    assert sorted(s["count"] for s in stacks) == [2, 3]
    for s in stacks:
        assert abs(s["top"][2] - (cam.z + s["count"] * wcu.CUBE_M)) < 1e-9


def test_dark_and_pale_colours():
    cam = camera()
    truth = [(0.20, 0.25, 0, 1), (0.45, 0.30, 0, 1)]
    for color in ((120, 30, 30), (60, 60, 220), (40, 180, 40)):  # dark blue, red, green
        stacks, _ = wcu.find_stacks(render(cam, truth, color), cam)
        assert len(stacks) == 2, color


def test_small_things_ignored():
    cam = camera()
    img = np.full((720, 1280, 3), WOOD, np.uint8)
    q = np.round(cam.project([cam.table_point(0.3, 0.3)])[0]).astype(int)
    cv2.circle(img, tuple(q), 10, (40, 40, 220), -1)  # a sticker
    stacks, rejected = wcu.find_stacks(img, cam)
    assert stacks == [] and rejected == []


def test_outside_workspace_ignored():
    cam = camera()
    stacks, _ = wcu.find_stacks(render(cam, [(0.80, 0.30, 0, 1)]), cam)  # past the red line
    assert stacks == []


def test_floor_and_red_line():
    """A dark floor beside the table and the red tape across it: a cube next to the tape and a tall stack whose top
    is seen over the floor are both found (2026-12-16: the tape joined a cube to the floor, the floor hid tall tops)."""
    cam = camera()
    floor = np.full((720, 1280, 3), (70, 75, 80), np.uint8)
    table = wcu.workspace_mask(cam, floor.shape, wcu.TABLE)
    red = wcu.workspace_mask(cam, floor.shape, (wcu.RED_LINE, wcu.TABLE[1]))
    img = render(cam, [(0.60, 0.45, 20, 1), (0.30, 0.08, 0, 3)])
    wood = np.all(img == WOOD, axis=2)
    img[wood & (table == 0)] = floor[wood & (table == 0)]
    img[wood & (red > 0)] = (50, 50, 200)
    stacks, rejected = wcu.find_stacks(img, cam)
    assert sorted(s["count"] for s in stacks) == [1, 3] and not rejected

import math

import cv2
import numpy as np

from gr_blocks_ros.tools import kinect_letters as kl
from gr_blocks_ros.tools import webcam_letters as wl
from test_webcam_cubes import camera, render


def letter_face(letter, fg, bg, n=64):
    img = np.full((n, n, 3), bg, np.uint8)
    cv2.putText(img, letter, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.8, fg, 6, cv2.LINE_AA)
    return img


def test_feature_ignores_colours():
    """A blue letter on a pale face and a white letter on a dark face give the same feature."""
    a = wl.letter_feature(letter_face("G", (230, 160, 40), (215, 215, 210)))
    b = wl.letter_feature(letter_face("G", (250, 250, 250), (120, 30, 30)))
    c = wl.letter_feature(letter_face("U", (250, 250, 250), (120, 30, 30)))
    score = lambda f, g: kl.letter_scores(f, {"x": [g]})["x"]
    assert score(a, b) > 0.9 and score(a, b) > score(a, c) + 0.1


def test_face_corners_not_mirrored():
    """Seen from outside, top-left -> top-right runs to the viewer's right (a mirrored face would read backwards)."""
    st = {"xy": np.array([0.3, -0.3]), "foot": np.array([0.3, -0.3, -0.06]), "yaw": 0.2, "count": 1}
    m = np.array([math.cos(0.2), math.sin(0.2), 0.0])
    c = wl.face_corners(st, 0, m)
    up = c[0] - c[3]
    right = c[1] - c[0]
    assert up[2] > 0 and np.allclose(np.cross(right, up) / np.linalg.norm(np.cross(right, up)), m)  # right x up = out


def test_visible_faces():
    cam = camera()
    img = render(cam, [(0.30, 0.30, 20, 2)])
    from gr_blocks_ros.tools import webcam_cubes as wcu
    stacks, _ = wcu.find_stacks(img, cam)
    faces = wl.visible_faces(stacks[0], cam, img)
    assert set(faces) == {0, 1}
    assert [k for _, _, k in faces[1]].count("top") == 1 and all(k == "side" for _, _, k in faces[0])
    assert all(w >= wl.MIN_FACING for lv in faces.values() for _, w, _ in lv)

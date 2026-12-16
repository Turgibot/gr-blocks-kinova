"""gr_blocks_ros.tools.kinect_letters on drawn faces (grey-white letters on blue, like the cubes):
python3 -m pytest gr_blocks/test/test_kinect_letters.py"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.tools import kinect_letters as L  # noqa: E402

LETTERS = "GUYW"


def face(letter, turn=0, shift=(0, 0), noise=0.0, seed=0):
    """A FACE_PX face: the letter in light grey on saturated blue, turned by 90 deg * turn and shifted (px)."""
    img = np.full((L.FACE_PX, L.FACE_PX, 3), (230, 140, 60), np.uint8)  # BGR blue
    cv2.putText(img, letter, (14 + shift[0], 50 + shift[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (210, 210, 210), 5)
    img = np.ascontiguousarray(np.rot90(img, turn))
    if noise:
        img = np.clip(img + np.random.default_rng(seed).normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


@pytest.fixture
def templates():
    return {c: [L.letter_feature(face(c))] for c in LETTERS}


@pytest.mark.parametrize("letter", LETTERS)
@pytest.mark.parametrize("turn", [0, 1, 2, 3])
def test_reads_each_letter_in_every_turn(letter, turn, templates):
    feats = [L.letter_feature(face(letter, turn, shift=(2, -2), noise=12, seed=turn))]
    assert L.read_cube(feats, templates)[0] == letter


def test_an_unknown_letter_unlike_the_set_is_not_forced_into_it(templates):
    """Only a letter unlike every enrolled one: a drawn X scores 0.62 as Y (their upper strokes are alike)."""
    feats = [L.letter_feature(face("Z", noise=8)), L.letter_feature(face("Z", 1, noise=8, seed=1))]
    assert L.read_cube(feats, templates)[0] == "?"


def test_templates_save_and_load(tmp_path, templates):
    path = L.save_templates(templates, str(tmp_path / "letters" / L.TEMPLATES))
    back = L.load_templates(path)
    assert sorted(back) == sorted(LETTERS) and np.allclose(back["G"][0], templates["G"][0])


def test_a_face_seen_edge_on_counts_little(templates):
    """A clear G and an almost edge-on smear (2026-12-15: equal weights gave '?')."""
    smear = np.full((L.FACE_PX, L.FACE_PX, 3), (230, 150, 120), np.uint8)
    smear = np.clip(smear + np.random.default_rng(3).normal(0, 25, smear.shape), 0, 255).astype(np.uint8)
    feats = [L.letter_feature(face("G", noise=10)), L.letter_feature(smear)]
    assert L.read_cube(feats, templates, facing=[0.95, 0.32])[0] == "G"

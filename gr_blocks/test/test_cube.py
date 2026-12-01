"""Unit tests of gr_blocks_ros.cubes.cube (no ROS)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.cubes.cube import DEFAULT_COLOR, FACES, Face, cube_ids, cubes, parse_cube  # noqa: E402


def cfg(towers=None, placed=None, table=None):
    return {"towers": {"sim": towers or {}, "real": {}}, "placed": {"sim": placed or {}, "real": {}}, "cubes": table or {}}


def test_default_cube_shows_its_id():
    c = parse_cube("R", None)
    assert all(c.label(f) == "R" for f in FACES) and c.color == DEFAULT_COLOR


def test_text_everywhere():
    c = parse_cube("A2", "A")
    assert c.id == "A2" and all(c.label(f) == "A" for f in FACES)


def test_faces_all_and_override():
    c = parse_cube("S", {"faces": {"all": "*", "+z": "B", "-x": {"image": "img/p.png"}}, "color": "yellow"})
    assert c.label("+z") == "B" and c.label("+x") == "*" and c.label() == "p.png" and c.color == "yellow"
    assert c.face("-x") == Face(image="img/p.png")


def test_missing_faces_are_blank():
    c = parse_cube("P", {"faces": {"-x": {"text": "Q", "color": "red"}}})
    assert c.label() == "Q" and c.face().color == "red" and c.color == DEFAULT_COLOR and c.label("+x") == "" and c.face("+z") == Face()


@pytest.mark.parametrize("cube_id, value", [("a-b", None), ("A", {"faces": {"top": "x"}}), ("A", {"size": 1}),
                                            ("A", {"faces": {"all": {"text": "x", "image": "y"}}}), ("A", 3)])
def test_bad_cubes(cube_id, value):
    with pytest.raises(ValueError):
        parse_cube(cube_id, value)


def test_ids_order_and_repeats():
    assert cube_ids(cfg({"3": "WG", "1": ["A1", "B"]}, {"Z": {"xy": [0, 0]}}), "sim") == ["A1", "B", "W", "G", "Z"]
    with pytest.raises(ValueError, match="more than once"):
        cube_ids(cfg({"1": "AA"}), "sim")


def test_cubes_from_config():
    out = cubes(cfg({"2": ["A1", "A2"]}, table={"A1": "A", "A2": "A"}), "sim")
    assert list(out) == ["A1", "A2"] and out["A2"].label() == "A"

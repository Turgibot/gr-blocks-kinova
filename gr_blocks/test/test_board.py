"""Unit tests of gr_blocks_ros.cubes.board (no ROS): starting poses, stacks, facts, the grid view."""
import copy
import json
import math
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gr_blocks_ros import config  # noqa: E402
from gr_blocks_ros.cubes.board import Board, start_poses  # noqa: E402
from gr_blocks_ros.cubes.geometry import Geometry  # noqa: E402

CFG = config.resolve(parent=os.path.join(HERE, "..", "config", "gr_blocks.json"))
G = Geometry(CFG)


def cfg_with(**over):
    c = copy.deepcopy(CFG)
    c.update(over)
    return c


def test_towers_start_on_the_grid():
    poses = start_poses(CFG, "sim", G)
    assert list(poses) == list("RETHOMSLABWF")
    assert poses["H"] == (*G.cell(2, 3), 0.0)


def test_placed():
    c = cfg_with(placed={"sim": {"Z": {"on": "Y"}, "Y": {"xy": [0.7, 0.2], "yaw": 30}, "Q": {"on": "H"}}, "real": {}})
    poses = start_poses(c, "sim", G)
    assert poses["Y"] == pytest.approx((0.7, 0.2, G.level(0), math.radians(30)))
    assert poses["Z"] == pytest.approx((0.7, 0.2, G.level(1), math.radians(30)))
    assert poses["Q"] == pytest.approx((*G.cell(2, 4), 0.0))
    facts = Board(G, poses).facts()
    assert {("ontable", "Y"), ("on", "Z", "Y"), ("clear", "Z"), ("on", "Q", "H"), ("clear", "Q")} <= facts


@pytest.mark.parametrize("placed, match", [({"P": {"on": "K"}, "K": {"on": "P"}}, "cycle"), ({"P": {"on": "nope"}}, "not a cube"),
                                           ({"P": {"xy": [0.85, G.columns_y]}}, "same place"), ({"P": {"x": 1}}, "expected"),
                                           ({"A": {"xy": [0.5, 0.0]}}, "more than once")])
def test_bad_placed(placed, match):
    with pytest.raises(ValueError, match=match):
        start_poses(cfg_with(placed={"sim": placed, "real": {}}), "sim", G)


def test_tower_outside_grid():
    with pytest.raises(ValueError, match="column 9"):
        start_poses(cfg_with(towers={"sim": {"9": "A"}, "real": {}}), "sim", G)


def old_facts(db):
    """The facts of the old db[column][row] (the reference)."""
    out = set()
    for column in db:
        cubes = [c for c in column if c]
        if cubes:
            out |= {("ontable", cubes[0]), ("clear", cubes[-1])}
            out |= {("on", a, b) for b, a in zip(cubes, cubes[1:])}
    return out


def test_facts_and_grid_match_the_old_db_on_random_boards():
    rng = random.Random(3)
    for _ in range(200):
        letters = rng.sample("ABCDEFGHIJKLMNOP", rng.randint(1, 14))
        db = [[None] * G.rows for _ in range(G.columns)]
        for letter in letters:
            column = rng.choice([c for c in range(G.columns) if db[c][-1] is None])
            db[column][db[column].index(None)] = letter
        poses = {db[c][r]: (*G.cell(c, r), 0.0) for c in range(G.columns) for r in range(G.rows) if db[c][r]}
        board = Board(G, poses)
        assert board.facts() == old_facts(db)
        assert board.grid() == db
        assert board.off_grid() == []


def test_stacks_with_noise_and_off_grid():
    board = Board(G, {"A": (0.6, 0.1, G.level(0) + 0.004, 0.2), "B": (0.605, 0.098, G.level(1) - 0.003, 0.25),
                      "C": (*G.cell(0, 0), 0.0)})
    assert board.stacks() == [["A", "B"], ["C"]]
    assert board.facts() == {("ontable", "A"), ("on", "B", "A"), ("clear", "B"), ("ontable", "C"), ("clear", "C")}
    assert board.off_grid() == [["A", "B"]] and board.column_at((0.6, 0.1)) is None and board.column_at(G.cell(0, 0)) == 0
    assert board.top_z(["A", "B"]) == pytest.approx(G.level(1) - 0.003 + G.cube_size / 2)
    assert board.top_z([]) == G.table_z

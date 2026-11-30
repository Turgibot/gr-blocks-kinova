"""No regression against the code before the experiment refactor (test/baseline.json, made by make_baseline.py at commit
c6852c0): with today's gr_blocks.json the cells, the MoveIt boxes and every call play() makes to the arm are the same.
Needs ROS sourced (the experiment imports rclpy; nothing is started):  python3 -m pytest gr_blocks/test/test_regression.py
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fake_arm import FakeArm  # noqa: E402
from gr_blocks_ros import config  # noqa: E402
from gr_blocks_ros.geometry import Geometry, towers  # noqa: E402

PARENT = os.path.join(HERE, "..", "config", "gr_blocks.json")
TOL = 1e-12

with open(os.path.join(HERE, "baseline.json")) as f:
    BASE = json.load(f)


@pytest.fixture(scope="module")
def cfg():
    return config.resolve(parent=PARENT)


def close(a, b):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= 1e-9
    return a == b


def test_cells(cfg):
    g = Geometry(cfg)
    for c, column in enumerate(BASE["cells"]):
        for r, cell in enumerate(column):
            assert all(abs(u - v) < TOL for u, v in zip(g.cell(c, r), cell)), (c, r)


def test_boxes(cfg):
    g = Geometry(cfg)
    for new, old in ((g.table_box(), BASE["table_box"]), (g.ramp_box(), BASE["ramp_box"])):
        for u, v in zip(new, old):
            assert all(abs(a - b) < TOL for a, b in zip(u, v))


def make_experiment(cfg, mode, arm):
    from gr_blocks_ros import experiment as ex
    e = ex.Experiment(arm, Geometry(cfg), towers(cfg, mode), free_play=True)
    e._observe_pose = arm.ee_pose()
    return e


def play(e, move):
    e.play(*move)


@pytest.mark.parametrize("mode", ["sim", "real"])
def test_plays(cfg, mode):
    """Every call of every move, in order (positions to 1e-9 m)."""
    arm = FakeArm()
    e = make_experiment(cfg, mode, arm)
    for i, trace in enumerate(BASE["plays"][mode]["moves"]):
        arm.calls = []
        play(e, trace["move"])
        assert close(arm.calls, trace["calls"]), f"{mode} move {i} {trace['move']}"
    for err in BASE["plays"][mode]["errors"]:
        with pytest.raises(ValueError, match=err["error"]):
            play(e, err["move"])


def test_world(cfg):
    from gr_blocks_ros.cube import cubes
    from gr_blocks_ros.world import world_sdf
    textures = os.path.join(HERE, "..", "worlds", "textures")
    assert world_sdf(Geometry(cfg), towers(cfg, "sim"), cubes(cfg, "sim"), textures) == BASE["world"]

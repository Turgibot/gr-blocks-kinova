"""Unit tests of the Experiment base class with a FakeArm (no ROS started): yaw, free placement, the transit over
off-grid cubes, the MoveIt scene, refresh() from a vision hook, the user's move syntax."""
import copy
import io
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fake_arm import FakeArm  # noqa: E402
from gr_blocks_ros import config  # noqa: E402
from gr_blocks_ros.experiments.experiment_base import Experiment, Move, fold_yaw  # noqa: E402

CFG = config.resolve(parent=os.path.join(HERE, "..", "config", "gr_blocks.json"))


def make(placed=None, towers=None, moveit_cubes=False, cls=Experiment):
    cfg = copy.deepcopy(CFG)
    cfg.update(mode="sim", moveit_cubes=moveit_cubes)
    cfg["placed"] = {"sim": placed or {}, "real": {}}
    if towers is not None:
        cfg["towers"] = {"sim": towers, "real": {}}
    arm = FakeArm()
    e = cls(cfg, arm)
    e._observe_pose = arm.ee_pose()
    return e, arm


def iks(arm):
    return [c[1] for c in arm.calls if c[0] == "ik"]


def heading(call):
    d = np.subtract(call["target"], call["position"])
    return math.atan2(d[1], d[0])


@pytest.mark.parametrize("yaw_deg, expect", [(0, 0), (20, 20), (70, -20), (-30, -30), (90, 0), (135, -45), (44, 44)])
def test_fold_yaw(yaw_deg, expect):
    assert math.degrees(fold_yaw(math.radians(yaw_deg))) == pytest.approx(expect, abs=1e-9)


def test_rotated_cube_is_reached_along_its_face():
    e, arm = make(placed={"P": {"xy": [0.75, 0.25], "yaw": 70}}, towers={})
    e.pick_and_place(Move("P", xy=(0.75, -0.2)))
    calls = iks(arm)
    reach = calls[0]
    assert reach["align"] is True and heading(reach) == pytest.approx(math.radians(-20))  # folded: the -20 deg face
    center = np.array([0.75, 0.25, e.geometry.level(0) + e.TILT_GRASP_RAISE])  # on the table: tilted, raised grip
    assert np.allclose(reach["target"], center)
    for c in calls[1:-2]:  # every carry move keeps the heading (no turn asked)
        assert heading(c) == pytest.approx(math.radians(-20))
    assert e.board.poses["P"] == pytest.approx((0.75, -0.2, e.geometry.level(0), math.radians(70)))


def test_requested_yaw_turns_the_hand():
    e, arm = make(placed={"P": {"xy": [0.75, 0.25], "yaw": 10}}, towers={})
    e.pick_and_place(Move("P", xy=(0.75, -0.2), yaw=math.radians(-20)))
    calls = iks(arm)
    assert heading(calls[0]) == pytest.approx(math.radians(10))
    release = [c[0] for c in arm.calls].index("release")
    lower = [c for c in arm.calls[:release] if c[0] == "ik"][-1][1]
    assert heading(lower) == pytest.approx(math.radians(-20))  # the hand turned by -30 deg
    assert e.board.poses["P"][3] == pytest.approx(math.radians(-20))


def test_transit_climbs_over_an_off_grid_stack():
    path = [(0.75, 0.25), (0.75, -0.25)]
    e, _ = make(placed={"P": {"xy": list(path[0])}}, towers={})
    low = e._transit_profile(path[0], path[1], [], e.geometry.table_z + 0.0725)
    tower_top = e.geometry.level(3) + e.size / 2
    high = e._transit_profile(path[0], path[1], [((0.76, 0.0), tower_top + 0.0725)], e.geometry.table_z + 0.0725)
    far = e._transit_profile(path[0], path[1], [((0.95, 0.0), tower_top + 0.0725)], e.geometry.table_z + 0.0725)
    assert max(z for _, z, _ in low) == pytest.approx(e.geometry.table_z + 0.0725)
    assert max(z for _, z, _ in high) == pytest.approx(tower_top + 0.0725)
    assert [z for _, z, _ in far] == [z for _, z, _ in low]  # 0.2 m off the path: does not count
    xy0, _, f0 = high[0]
    xy1, _, f1 = high[-1]
    assert np.allclose(xy0, path[0]) and np.allclose(xy1, path[1]) and (f0, f1) == (0.0, 1.0)


def test_place_errors():
    e, _ = make(placed={"P": {"xy": [0.75, 0.25]}, "K": {"on": "P"}})
    with pytest.raises(ValueError, match="taken by"):
        e.pick_and_place(Move("K", xy=(0.77, 0.26)))
    with pytest.raises(ValueError, match="has cubes on top"):
        e.pick_and_place(Move("P", xy=(0.6, -0.2)))
    with pytest.raises(ValueError, match="cannot put"):
        e.pick_and_place(Move("K", on="K"))
    with pytest.raises(ValueError, match="has cubes on top"):
        e.pick_and_place(Move("H", on="T"))  # T is under H
    with pytest.raises(ValueError, match="no cube"):
        e.pick_and_place(Move("nope", column=0))
    with pytest.raises(ValueError, match="column 9"):
        e.pick_and_place(Move("H", column=9))


def test_on_a_cube_and_facts():
    e, _ = make(placed={"P": {"xy": [0.75, 0.25], "yaw": 30}})
    e.pick_and_place(Move("H", on="P"))
    assert ("on", "H", "P") in e.board.facts() and ("clear", "T") in e.board.facts()
    x, y, z, _ = e.board.poses["H"]
    assert (x, y) == pytest.approx((0.75, 0.25)) and z == pytest.approx(e.geometry.level(1))


def test_moveit_scene_setup_and_leftovers():
    class Arm(FakeArm):
        scene_world = ["table", "cube_R", "cube_OLD"]
        scene_attached = ["cube_X"]
    e, _ = make(moveit_cubes=True)
    e.arm = arm = Arm()
    e.refresh(force=True)
    names = [c[0] for c in arm.calls]
    assert names == ["detach", "remove", "boxes"]
    assert arm.calls[1][1]["names"] == ["cube_OLD"]
    assert sorted(b[0] for b in arm.calls[2][1]["boxes"]) == sorted(f"cube_{i}" for i in "RETHOMSLABWF")


def test_refresh_from_vision_updates_only_what_moved():
    class Vision(Experiment):
        seen = {}

        def observe_cubes(self):
            poses = dict(self.board.poses)
            poses.update(self.seen)
            return poses
    e, arm = make(moveit_cubes=True, cls=Vision)
    x, y, z, _ = e.board.poses["H"]
    e.seen = {"H": (x + 0.0005, y, z, 0.0), "T": (0.7, 0.3, e.geometry.level(0), 0.2)}  # H: within 1 mm
    e.refresh()
    assert [c[0] for c in arm.calls] == ["boxes"] and [b[0] for b in arm.calls[0][1]["boxes"]] == ["cube_T"]
    assert e.board.poses["T"] == pytest.approx((0.7, 0.3, e.geometry.level(0), 0.2))
    assert e.board.poses["H"][0] == pytest.approx(x)  # not counted as moved


def test_ask_move(monkeypatch):
    e, _ = make()
    monkeypatch.setattr(sys, "stdin", io.StringIO("bad\n3 0\nH on R\nH to 2\nH at 0.7 -0.1\nH at 0.7 -0.1 30\n"))
    assert e.ask_move() == (3, 0)
    assert e.ask_move() == Move("H", on="R")
    assert e.ask_move() == Move("H", column=2)
    assert e.ask_move() == Move("H", xy=(0.7, -0.1))
    assert e.ask_move() == Move("H", xy=(0.7, -0.1), yaw=math.radians(30))
    assert e.ask_move() is None  # end of input


def test_layout_none():
    cfg = copy.deepcopy(CFG)
    cfg.update(mode="sim", towers={"sim": {}, "real": {}}, placed={"sim": {"P": {"xy": [0.75, 0.0]}}, "real": {}})
    cfg["layout"] = dict(cfg["layout"], type="none")
    e = Experiment(cfg, FakeArm())
    e._observe_pose = e.arm.ee_pose()
    e.pick_and_place(Move("P", xy=(0.75, 0.2)))
    assert e.board.poses["P"][:2] == pytest.approx((0.75, 0.2))
    with pytest.raises(ValueError, match="no grid column"):
        e.pick_and_place(Move("P", column=1))

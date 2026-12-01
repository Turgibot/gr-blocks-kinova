"""The experiment folders (gr_blocks_ros/experiments/*): their configs resolve, their classes load, and whole runs with a FakeArm and
typed input behave (word_game builds HER with the score, word_demo plans and builds a word, _template ends at its goal).
Needs ROS sourced and the package built (installed data: poses.json, blockworld.json); nothing is started."""
import io
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fake_arm import FakeArm  # noqa: E402
from gr_blocks_ros import config  # noqa: E402
from gr_blocks_ros.cubes.board import start_poses  # noqa: E402
from gr_blocks_ros.cubes.cube import cubes  # noqa: E402
from gr_blocks_ros.experiments.experiment import load  # noqa: E402
from gr_blocks_ros.experiments.experiment_base import Experiment  # noqa: E402
from gr_blocks_ros.experiments.experiment_loader import load_class  # noqa: E402
from gr_blocks_ros.cubes.geometry import Geometry  # noqa: E402
from gr_blocks_ros.cubes.textures import face_textures  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PARENT = os.path.join(REPO, "gr_blocks", "config", "gr_blocks.json")
EXPERIMENTS = os.path.join(REPO, "gr_blocks", "gr_blocks_ros", "experiments")
FOLDERS = sorted(d for d in os.listdir(EXPERIMENTS)
                 if os.path.isdir(os.path.join(EXPERIMENTS, d)) and not d.startswith("__"))  # not __pycache__


def run(folder, typed, *overrides, mode="sim"):
    """A whole run of experiments/<folder> with a FakeArm and `typed` as the user's input; returns (experiment, output)."""
    folder = os.path.join(EXPERIMENTS, folder)
    cfg = config.resolve(folder, [f'mode="{mode}"', *overrides], parent=PARENT)
    e = load_class(folder)(cfg, FakeArm(), folder)
    stdin, stdout = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(typed), io.StringIO()
    try:
        e.run()
        return e, sys.stdout.getvalue()
    finally:
        sys.stdin, sys.stdout = stdin, stdout


def test_folders():
    assert {"word_game", "word_demo", "_template"} <= set(FOLDERS)


@pytest.mark.parametrize("folder", FOLDERS)
@pytest.mark.parametrize("mode", ["sim", "real"])
def test_config_cubes_poses(folder, mode, tmp_path):
    cfg = config.resolve(os.path.join(EXPERIMENTS, folder), [f'mode="{mode}"'], parent=PARENT)
    g = Geometry(cfg)
    poses = start_poses(cfg, mode, g)
    cs = cubes(cfg, mode)
    assert set(poses) == set(cs)
    face_textures(cs, str(tmp_path), os.path.join(REPO, "gr_blocks", "worlds", "textures"), os.path.join(EXPERIMENTS, folder))
    assert issubclass(load_class(os.path.join(EXPERIMENTS, folder)), Experiment)


def test_loader(tmp_path):
    assert load_class(None) is Experiment and load_class(str(tmp_path)) is Experiment  # no experiment.py
    (tmp_path / "experiment.py").write_text("from gr_blocks_ros.experiments.experiment_base import Experiment\n"
                                            "class A(Experiment): pass\nclass B(A): pass\n")
    with pytest.raises(TypeError, match="expected one subclass"):
        load_class(str(tmp_path))
    (tmp_path / "experiment.py").write_text("from gr_blocks_ros.experiments.experiment_base import Experiment\n"
                                            "class A(Experiment): pass\nclass B(A): pass\nEXPERIMENT = B\n")
    assert load_class(str(tmp_path)).__name__ == "B"
    helper = tmp_path / "sub"
    helper.mkdir()
    (helper / "sub_helpers.py").write_text("VALUE = 3\n")
    (helper / "experiment.py").write_text("from gr_blocks_ros.experiments.experiment_base import Experiment\nimport sub_helpers\n"
                                          "class C(Experiment):\n    VALUE = sub_helpers.VALUE\n")
    assert load_class(str(helper)).VALUE == 3


def test_entry_load(tmp_path):
    cfg, folder = load(["--experiment", os.path.join(EXPERIMENTS, "word_demo"), "custom.word=HER"])
    assert cfg["custom"]["word"] == "HER" and folder.endswith("word_demo")
    path = config.write(config.resolve(os.path.join(EXPERIMENTS, "_template"), parent=PARENT), str(tmp_path / "r.json"))
    cfg, folder = load(["--config", path, "gui=false"])
    assert folder.endswith("_template") and cfg["gui"] is False and cfg["cube"]["size"] == 0.04


def test_word_game_builds_her():
    e, out = run("word_game", "HER\n2 0\n2 1\n0 2\n", "free_play=false")
    assert "HER: minimum 3 moves" in out and "HER is built in 3 moves (minimum 3). Score: 10 / 10. Game over." in out
    assert e.board.column(2) == ["R", "E", "H"]


def test_word_game_score_and_reset():
    e, out = run("word_game", "nope\nr\nHER\n2 0\n0 1\n2 0\n1 2\n", "free_play=false")
    assert "'NOPE' is not in the vocabulary" in out and "HER is built in 4 moves (minimum 3). Score: 9 / 10" in out
    assert [c[0] for c in e.arm.calls].count("reset") == 1


def test_word_game_free_play():
    e, out = run("word_game", "\n2 0\n", "free_play=true")
    assert "Free play" in out and "moves: 1" in out and e.board.column(0) == ["H"]


def test_word_demo():
    e, out = run("word_demo", "\n", "custom.word=HER")
    assert "HER is built in" in out and ("on", "H", "E") in e.board.facts() and ("on", "E", "R") in e.board.facts()
    assert "move 1/" in out


def test_word_demo_impossible():
    e, out = run("word_demo", "\n", "custom.word=GUY")  # the sim has no G, U, Y
    assert "cannot be built" in out and e.moves == 0


def test_template_reaches_its_goal():
    e, out = run("_template", "\nheart on arrow\nstar at 0.75 -0.12 0\ntwo at 0.74 0.12 0\none on two\n")
    assert "on one two holds after 4 moves." in out and e.OPEN_MM == 65.0 and e.board.poses["star"][3] == pytest.approx(0.0, abs=1e-12)
    assert e.board.poses["two"][3] == 0.0


def test_template_rotated_cubes_and_failures():
    e, out = run("_template", "\nheart on arrow\nstar on star\nstar at 0.7 0.0 90\n")
    assert out.count("move failed") == 1 and "cannot put star on 'star'" in out
    assert ("on", "heart", "arrow") in e.board.facts()

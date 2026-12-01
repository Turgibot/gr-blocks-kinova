"""scripts/new_experiment.sh (tools/new_experiment.py): names are cleaned and checked, and a created folder
resolves, loads and runs to its goal with a FakeArm in both modes. Needs ROS sourced and the package built."""
import io
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fake_arm import FakeArm  # noqa: E402
from gr_blocks_ros import config  # noqa: E402
from gr_blocks_ros.experiments.experiment_loader import load_class  # noqa: E402
from gr_blocks_ros.tools.new_experiment import class_name, clean_name, create  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PARENT = os.path.join(REPO, "gr_blocks", "config", "gr_blocks.json")
SCRIPT = os.path.join(REPO, "scripts", "new_experiment.sh")


def test_names():
    assert clean_name("  my first  exp ") == "my_first_exp" and clean_name("grasp-2") == "grasp-2"
    for bad in ("", "   ", "_mine", "__pycache__", "a/b", "ä", "x.y", "-x"):
        with pytest.raises(ValueError):
            clean_name(bad)
    assert class_name("my-first_exp") == "MyFirstExpExperiment" and class_name("2arms") == "E2armsExperiment"


@pytest.mark.parametrize("mode,moves", [("sim", "H on L\n"), ("real", "G on Y\n")])
def test_created_folder_runs_to_its_goal(tmp_path, mode, moves):
    folder = create("my exp".replace(" ", "_"), str(tmp_path))
    assert sorted(os.listdir(folder)) == ["README.md", "experiment.json", "experiment.py"]
    with pytest.raises(FileExistsError):
        create("my_exp", str(tmp_path))
    cfg = config.resolve(folder, [f'mode="{mode}"'], parent=PARENT)
    cls = load_class(folder)
    assert cls.__name__ == "MyExpExperiment"
    e = cls(cfg, FakeArm(), folder)
    stdin, stdout = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO("\n" + moves), io.StringIO()
    try:
        e.run()
        out = sys.stdout.getvalue()
    finally:
        sys.stdin, sys.stdout = stdin, stdout
    assert f"{' '.join(e.goal)} holds after 1 moves." in out


def test_script_asks_and_rejects(tmp_path):
    r = subprocess.run([SCRIPT, "--dir", str(tmp_path)], input="_bad\nhello world\n", capture_output=True, text=True)
    assert r.returncode == 0 and "may not start with '_'" in r.stdout
    assert os.path.isfile(tmp_path / "hello_world" / "experiment.py")
    r = subprocess.run([SCRIPT, "hello world", "--dir", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 1 and "already exists" in r.stdout

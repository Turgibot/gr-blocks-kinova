"""gr_blocks_ros.tools.calibrate_all: the resolved config written again with the new table:
python3 -m pytest gr_blocks/test/test_calibrate_all.py"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros import config as C  # noqa: E402
from gr_blocks_ros.tools import calibrate_all as A  # noqa: E402
from gr_blocks_ros.tools.table_calibrate import calibration_record, write_record  # noqa: E402

PARENT = os.path.join(os.path.dirname(__file__), "..", "config", "gr_blocks.json")


def test_resolve_again_takes_the_newest_table(empty_calibration_dir, tmp_path):
    overrides = ['mode="real"', "use_fake_hardware=false"]
    path = str(tmp_path / "resolved.json")
    write_record("table", calibration_record({"corner": [0.1, -0.05], "yaw_deg": -1.0, "z": -0.06}, (1.0, 0.6), {}))
    C.write(C.resolve(None, overrides, PARENT), path)
    import time
    time.sleep(1.1)  # the next file's name (its time) sorts after
    write_record("table", calibration_record({"corner": [0.2, -0.07], "yaw_deg": -2.5, "z": -0.07}, (1.0, 0.6), {}))
    A.resolve_again(path)
    with open(path) as f:
        cfg = json.load(f)
    assert cfg["table"]["pose"]["corner"] == [0.2, -0.07] and cfg[C.RESOLVED]["overrides"] == overrides


def test_the_kinect_step_asks_again_after_a_failure(monkeypatch, tmp_path):
    """A failed Kinect calibration (the stack forgotten) asks to fix the cubes and reads again; the table is not redone."""
    from gr_blocks_ros.tools import kinect_calibrate, table_calibrate
    tables = iter([("old.json", {}), ("new.json", {})])
    monkeypatch.setattr(table_calibrate, "newest_table_record", lambda: next(tables))
    monkeypatch.setattr(table_calibrate, "main", lambda: None)
    results = iter([None, "kinect.json"])
    calls = []
    monkeypatch.setattr(kinect_calibrate, "main", lambda: calls.append(1) or next(results))
    monkeypatch.setattr(A, "resolve_again", lambda path: path)
    answers = iter(["", ""])
    import gr_blocks_ros.experiments.experiment_base as eb
    monkeypatch.setattr(eb, "read_line", lambda prompt: next(answers))
    monkeypatch.setattr(sys, "argv", ["calibrate_all", "--config", str(tmp_path / "r.json")])
    A.main()
    assert len(calls) == 2

"""Unit tests of gr_blocks_ros.config (no ROS): python3 -m pytest gr_blocks/test/test_config.py"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros import config as C  # noqa: E402

REAL_PARENT = os.path.join(os.path.dirname(__file__), "..", "config", "gr_blocks.json")

PARENT = {
    "mode": "sim", "_mode": "sim | real",
    "moveit": True,
    "ramp_height": 0.08,
    "columns": 7,
    "table_size": [1.2, 0.6],
    "towers": {"sim": {"2": "RETH", "3": "OMSL"}, "real": {"3": "WG"}},
    "calibration": {"0 0": {"offset_mm": [0, 0, 0]}},
    "view": None,
}


@pytest.fixture
def parent_file(tmp_path):
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(PARENT))
    return str(path)


def experiment(tmp_path, child):
    folder = tmp_path / "exp"
    folder.mkdir()
    if child is not None:
        (folder / C.EXPERIMENT_JSON).write_text(json.dumps(child))
    return str(folder)


def strip(cfg):
    return {k: v for k, v in cfg.items() if k != C.RESOLVED}


# ---- no regression: nothing to merge gives the parent ----
def test_real_parent_unchanged_without_experiment():
    with open(REAL_PARENT) as f:
        assert strip(C.resolve(parent=REAL_PARENT)) == json.load(f)


def test_folder_without_json_gives_parent(tmp_path, parent_file):
    assert strip(C.resolve(experiment(tmp_path, None), parent=parent_file)) == PARENT


def test_inputs_not_changed():
    parent = json.loads(json.dumps(PARENT))
    C.merge(parent, {"towers": {"sim": {"1": "AB"}}, "ramp_height": 0.1})
    assert parent == PARENT


# ---- merge ----
def test_scalar_and_list_replace():
    cfg = C.merge(PARENT, {"ramp_height": 0.1, "table_size": [2.0, 1.0]})
    assert cfg["ramp_height"] == 0.1 and cfg["table_size"] == [2.0, 1.0] and cfg["columns"] == 7


def test_nested_dict_merges_but_data_map_replaces():
    cfg = C.merge(PARENT, {"towers": {"sim": {"1": "AB"}}})
    assert cfg["towers"]["sim"] == {"1": "AB"}  # the columns are data: replaced, not merged
    assert cfg["towers"]["real"] == {"3": "WG"}  # the other mode is kept


def test_calibration_replaced():
    assert C.merge(PARENT, {"calibration": {}})["calibration"] == {}


def test_unknown_key_is_an_error():
    with pytest.raises(C.ConfigError, match="rampheight"):
        C.merge(PARENT, {"rampheight": 0.1})


def test_unknown_nested_key_is_an_error():
    with pytest.raises(C.ConfigError, match="towers.simm"):
        C.merge(PARENT, {"towers": {"simm": {}}})


@pytest.mark.parametrize("child", [{"moveit": "true"}, {"moveit": 1}, {"columns": True}, {"columns": "7"},
                                   {"table_size": "1.2 0.6"}, {"towers": []}])
def test_type_mismatch_is_an_error(child):
    with pytest.raises(C.ConfigError):
        C.merge(PARENT, child)


def test_int_and_float_interchangeable_and_null_accepts_anything():
    cfg = C.merge(PARENT, {"columns": 9.0, "ramp_height": 0, "view": "1 2 3 0 0 0"})
    assert cfg["columns"] == 9.0 and cfg["ramp_height"] == 0 and cfg["view"] == "1 2 3 0 0 0"


def test_doc_strings():
    assert C.merge(PARENT, {"_ramp_height": "taller riser"})["_ramp_height"] == "taller riser"
    assert C.merge(PARENT, {"_comment": "a note"})["_comment"] == "a note"
    with pytest.raises(C.ConfigError, match="doc string"):
        C.merge(PARENT, {"_nothing": "x"})


def test_custom_is_free():
    cfg = C.merge(PARENT, {"custom": {"anything": {"goes": [1, 2]}}})
    assert cfg["custom"] == {"anything": {"goes": [1, 2]}}
    cfg = C.merge(cfg, {"custom": {"more": 1}})
    assert cfg["custom"] == {"anything": {"goes": [1, 2]}, "more": 1}


# ---- overrides ----
def test_overrides(parent_file):
    cfg = C.resolve(overrides=["mode=real", "moveit=false", "ramp_height=0.1", "towers.sim.2=AB",
                               'towers.real={"1": "XY"}', 'calibration.1 0={"offset_mm": [1, 2, 3]}'],
                    parent=parent_file)
    assert cfg["mode"] == "real" and cfg["moveit"] is False and cfg["ramp_height"] == 0.1
    assert cfg["towers"]["sim"] == {"2": "AB", "3": "OMSL"}  # one column of a data map edited
    assert cfg["towers"]["real"] == {"1": "XY"}  # a whole data map replaced
    assert cfg["calibration"] == {"0 0": {"offset_mm": [0, 0, 0]}, "1 0": {"offset_mm": [1, 2, 3]}}


@pytest.mark.parametrize("text", ["nokey=1", "towers.simm.2=AB", "moveit=yes", "novalue", "=1"])
def test_bad_overrides(parent_file, text):
    with pytest.raises(C.ConfigError):
        C.resolve(overrides=[text], parent=parent_file)


def test_override_after_experiment(tmp_path, parent_file):
    folder = experiment(tmp_path, {"mode": "real", "ramp_height": 0.1})
    cfg = C.resolve(folder, ["mode=sim"], parent=parent_file)
    assert cfg["mode"] == "sim" and cfg["ramp_height"] == 0.1


# ---- resolve, write, CLI ----
def test_resolve_records_sources(tmp_path, parent_file):
    folder = experiment(tmp_path, {"columns": 5})
    meta = C.resolve(folder, ["mode=real"], parent=parent_file)[C.RESOLVED]
    assert meta == {"parent": os.path.abspath(parent_file), "experiment": os.path.abspath(folder),
                    "experiment_json": os.path.join(os.path.abspath(folder), C.EXPERIMENT_JSON),
                    "overrides": ["mode=real"]}


def test_errors_name_the_experiment_file(tmp_path, parent_file):
    with pytest.raises(C.ConfigError, match=C.EXPERIMENT_JSON):
        C.resolve(experiment(tmp_path, {"bad": 1}), parent=parent_file)


def test_missing_folder(tmp_path, parent_file):
    with pytest.raises(C.ConfigError, match="does not exist"):
        C.resolve(str(tmp_path / "nope"), parent=parent_file)


def test_write_round_trip(tmp_path, parent_file):
    cfg = C.resolve(experiment(tmp_path, {"columns": 5}), parent=parent_file)
    path = C.write(cfg, str(tmp_path / "run" / "resolved.json"))
    assert C.load_json(path) == cfg


def test_cli(tmp_path, parent_file, capsys):
    out = tmp_path / "r.json"
    assert C.main(["--parent", parent_file, "--out", str(out), "columns=5"]) == 0
    assert C.load_json(str(out))["columns"] == 5
    assert C.main(["--parent", parent_file, "bogus=1"]) == 1
    assert "bogus" in capsys.readouterr().err

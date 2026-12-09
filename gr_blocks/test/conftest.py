"""Shared for all tests: the config's calibration layer reads an empty folder, never this machine's real calibration
(~/.config/gr_blocks/calibration), so the tests give the same results on every machine."""
import pytest


@pytest.fixture(autouse=True)
def empty_calibration_dir(tmp_path, monkeypatch):
    folder = tmp_path / "calibration"
    folder.mkdir()
    monkeypatch.setenv("GR_BLOCKS_CALIBRATION_DIR", str(folder))
    return folder

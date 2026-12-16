import os

import numpy as np

from gr_blocks_ros.tools.webcam_view import draw_aim, list_cameras, side_by_side


def test_list_cameras_by_port(tmp_path):
    names = [
        "pci-0000:00:14.0-usb-0:5.1:1.0-video-index0",
        "pci-0000:00:14.0-usb-0:5.1:1.0-video-index1",
        "pci-0000:00:14.0-usbv2-0:5.1:1.0-video-index0",
        "pci-0000:00:14.0-usb-0:7.4:1.0-video-index0",
    ]
    for n in names:
        (tmp_path / n).touch()
    cams = list_cameras(str(tmp_path))
    assert list(cams) == ["5.1", "7.4"]
    assert os.path.basename(cams["5.1"]) == names[0]


def test_list_cameras_none(tmp_path):
    assert list_cameras(str(tmp_path / "missing")) == {}


def test_side_by_side_and_aim():
    a = np.zeros((720, 1280, 3), np.uint8)
    b = np.zeros((480, 640, 3), np.uint8)
    row = side_by_side([a, b], width=1000)
    assert row.shape[1] == 1000 and row.shape[2] == 3
    draw_aim(a, "port 5.1")
    assert a[360, 640, 2] == 255  # the red centre cross

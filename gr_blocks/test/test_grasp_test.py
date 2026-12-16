"""gr_blocks_ros.tools.grasp_test's geometry, and the Kinect's stacks in base_link (synthetic images):
python3 -m pytest gr_blocks/test/test_grasp_test.py"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from gr_blocks_ros.tools import grasp_test as G  # noqa: E402
from gr_blocks_ros.tools import kinect_calibrate as K  # noqa: E402
import test_kinect_calibrate as tk  # noqa: E402


@pytest.mark.parametrize("yaw_deg, roll_deg", [(0, 0), (-2.2, 2.2), (30, -30), (50, 40), (-50, -40), (90, 0), (135, -45)])
def test_grasp_roll_puts_the_closing_axis_along_a_side(yaw_deg, roll_deg):
    r = G.grasp_roll(math.radians(yaw_deg))
    assert math.degrees(r) == pytest.approx(roll_deg, abs=1e-6) or abs(abs(math.degrees(r)) - 45) < 1e-6
    closing = (math.cos(r), -math.sin(r))  # Toucher / gr_arm: the closing axis at roll r
    side = math.atan2(closing[1], closing[0]) - math.radians(yaw_deg)
    assert abs(math.sin(2 * side)) < 1e-9  # along a side or across it: the same for a square


def test_grasp_point_depth_and_table_floor():
    assert np.allclose(G.grasp_point([0.4, -0.2, -0.023], -0.068, 0.025), [0.4, -0.2, -0.048])
    assert G.grasp_point([0.4, -0.2, -0.023], -0.068, 0.050)[2] == pytest.approx(-0.068 + G.MIN_ABOVE_TABLE_M)


def test_stacks_in_base_with_the_fitted_calibration():
    R, c = tk.camera_like_the_real_one()
    depth, rgb = tk.render(R, c, list(K.LAYOUT), scale=1.037, noise_m=0.001, smear_px=3)
    measured, _ = K.calibrate(depth, rgb, K.DEFAULT_K, tk.NO_DIST, list(K.LAYOUT),
                              tk.CORNER, tk.YAW, tk.TABLE_Z, tk.SIZE)
    stacks = K.stacks_in_base(depth, rgb, K.DEFAULT_K, tk.NO_DIST, measured)
    truth = K.truth_points(K.LAYOUT, tk.CORNER, tk.YAW, tk.TABLE_Z)
    assert len(stacks) == len(truth)
    for top, _ in truth:
        st = min(stacks, key=lambda s: np.linalg.norm(s["top"] - top))
        assert np.linalg.norm(st["top"] - top) < 0.004
        assert abs(math.degrees(st["yaw"]) - math.degrees(tk.YAW)) < 3.0  # the cubes sit square to the table

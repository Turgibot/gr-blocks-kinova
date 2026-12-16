"""The continuous joints of every trajectory point are wrapped into +-pi, never clipped (a clip froze joint 5 while the
others moved, and the gripper hit the base): python3 -m pytest gr_blocks/test/test_keep_inside_pi.py"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.arm.gr_arm import BOUND_MARGIN, CONTINUOUS, _keep_inside_pi  # noqa: E402


def same_angle(a, b, tol=BOUND_MARGIN + 1e-9):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b))) <= tol


def test_the_path_that_hit_the_base_still_turns_joint_5():
    """Joint 5 from -179.8 to -359.5 deg (MoveIt's path back to observe): every point keeps its angle."""
    track = np.radians(np.linspace(-179.8, -359.5, 20))
    wrapped = [_keep_inside_pi([0, 0, 0, 0, a, 0, 0])[4] for a in track]
    assert all(same_angle(w, a) for w, a in zip(wrapped, track))
    assert math.degrees(wrapped[-1]) == pytest.approx(0.5, abs=0.01)  # it ends at observe's 0.5 deg, not at -179.8


@pytest.mark.parametrize("a", np.radians([-720, -359.5, -181, -180, -179.8, 0, 179.8, 180, 181, 359.5, 725]))
def test_continuous_joints_wrapped_inside_pi(a):
    out = _keep_inside_pi([a] * 7)
    for i in range(7):
        if i in CONTINUOUS:
            assert abs(out[i]) <= math.pi - BOUND_MARGIN + 1e-12 and same_angle(out[i], a)
        else:
            assert out[i] == a  # joints 2, 4, 6 have limits: untouched


# ---- whole trajectories: _continuous_tracks (what _run_trajectory sends) ----
from gr_blocks_ros.arm.gr_arm import _continuous_tracks  # noqa: E402


def rows_with_j5(track_deg):
    return [[0.1, 0.2, 0.3, 0.4, math.radians(a), 0.6, 0.7] for a in track_deg]


def max_step_deg(rows, i):
    q = np.array(rows)[:, i]
    return float(np.degrees(np.abs(np.diff(q)).max())) if len(q) > 1 else 0.0


@pytest.mark.parametrize("track", [
    np.linspace(-179.8, -359.5, 20),                    # MoveIt's path back to observe (hit the base when clipped)
    np.linspace(-179.8, 0.5, 20),                       # the other way round
    [-178.0, -179.0, 179.5, 178.0, 170.0],              # already wrapped once (a 358.5 deg jump between two points)
    np.linspace(170.0, 400.0, 30),                      # more than half a turn past +pi
])
def test_no_jump_between_points_and_the_end_inside_pi(track):
    out = _continuous_tracks(rows_with_j5(track))
    assert max_step_deg(out, 4) <= max(np.abs(np.diff(np.unwrap(np.radians(track))))) * 180 / math.pi + 1e-6
    assert max_step_deg(out, 4) < 20  # the Joint Fault of 2026-12-02: one step of ~360 deg
    assert abs(out[-1][4]) <= math.pi - BOUND_MARGIN + 1e-12
    assert all(same_angle(o[4], math.radians(a)) for o, a in zip(out[:-1], track))  # the same angles, shifted by turns
    assert same_angle(out[-1][4], math.radians(track[-1]))
    assert [o[1] for o in out] == [0.2] * len(out)  # joint 2 (limited): untouched


def test_the_path_that_faulted_ends_at_observe():
    out = _continuous_tracks(rows_with_j5(np.linspace(-179.8, -359.5, 20)))
    assert math.degrees(out[-1][4]) == pytest.approx(0.5, abs=0.01)


def test_a_single_point_is_wrapped():
    out = _continuous_tracks([[0, 0, 0, 0, math.radians(-359.5), 0, 0]])
    assert math.degrees(out[0][4]) == pytest.approx(0.5, abs=1e-9)


def test_per_point_wrapping_would_have_jumped():
    """Yesterday's version (each point wrapped alone) on the same path: a ~360 deg step. Guards the test itself."""
    track = np.linspace(-179.8, -359.5, 20)
    per_point = [_keep_inside_pi(r) for r in rows_with_j5(track)]
    assert max_step_deg(per_point, 4) > 300

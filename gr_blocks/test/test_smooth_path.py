"""gr_blocks_ros.arm.smooth_path: the timing of a path through several points:
python3 -m pytest gr_blocks/test/test_smooth_path.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.arm import smooth_path as SP  # noqa: E402


def speeds(s, t):
    return np.diff(s) / np.diff(t)


def test_trapezoid_reaches_the_speed_and_stops_at_the_ends():
    s = np.linspace(0, 0.5, 51)
    t = SP.time_profile(s, [0.3] * 51, accel=0.6)
    v = speeds(s, t)
    assert v.max() <= 0.3 + 1e-9 and v.max() > 0.29
    assert v[0] < 0.1 and v[-1] < 0.1  # slow at both ends, no jump
    # 0.5 m at 0.3 m/s with 0.6 m/s2: 0.5 s up, 0.5 s down (0.15 m), 0.35 m at full speed: 1.17 s; total 2.17 s
    assert abs(t[-1] - (1.0 + 0.35 / 0.3)) < 0.05


def test_a_slow_last_part_is_reached_slowed_down():
    s = np.linspace(0, 0.33, 34)
    vmax = [0.35] * 31 + [0.08] * 3  # the last 3 cm slow
    t = SP.time_profile(s, vmax, accel=0.6)
    v = speeds(s, t)
    assert np.all(v[-3:] <= 0.08 + 1e-9)
    assert v[:25].max() > 0.3
    assert np.all(np.abs(np.diff(v)) < 0.12)  # no step in speed between two 1 cm points


def test_joint_limits_stretch_the_time():
    rows = [[0.0] * 7, [0.5] + [0.0] * 6]
    t = SP.fit_joint_limits(rows, np.array([0.0, 0.1]))
    assert abs(t[-1] - 0.5 / (0.5 * 1.3963)) < 1e-6


def test_a_turn_counts_as_length():
    from gr_blocks_ros.arm.gr_arm import _aim_quaternion
    q0 = tuple(_aim_quaternion(np.zeros(3), [0, 0, -1], 0.0))
    q1 = tuple(_aim_quaternion(np.zeros(3), [0, 0, -1], math.pi / 2))
    lengths = SP.segment_lengths((np.zeros(3), q0), [(np.zeros(3), q1, 0.1), (np.array([0.1, 0, 0]), q1, 0.1)])
    assert abs(lengths[0] - math.pi / 2 * SP.ROT_M_PER_RAD) < 1e-6 and abs(lengths[1] - 0.1) < 1e-9


def test_a_wrist_turn_slows_only_its_own_part():
    n = 41
    s = np.linspace(0, 0.4, n)
    rows = np.zeros((n, 7))
    rows[30:, 6] = 1.0  # joint 7 turns 1 rad between points 29 and 30 (1 cm)
    caps = SP.joint_speed_caps(s, rows)
    assert caps[30] < 0.02 and np.isinf(caps[10])
    t = SP.time_profile(s, np.minimum([0.35] * n, caps))
    t = SP.fit_joint_limits(rows, t)
    v = np.diff(s) / np.diff(t)
    assert v[:20].max() > 0.3  # full speed away from the turn
    assert np.all(np.abs(np.diff(rows, axis=0)) / np.diff(t)[:, None] <= 0.5 * np.array(SP.JOINT_LIMITS) + 1e-6)

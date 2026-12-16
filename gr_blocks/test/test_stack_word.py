"""gr_blocks_ros.tools.stack_word's planner: python3 -m pytest gr_blocks/test/test_stack_word.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros.tools import stack_word as W  # noqa: E402

SPOTS = [(x, y) for x in (0.3, 0.4, 0.5) for y in (-0.15, -0.30, -0.45)]


def stacks(*columns):
    """Stacks 0.2 m apart along x at y = -0.6 (away from the spots), letters bottom to top."""
    return [{"xy": (0.2 * k, -0.6), "yaw": 0.0, "letters": list(c)} for k, c in enumerate(columns)]


def tower_after(moves, state):
    return [st["letters"] for st in state if st["letters"]]


def test_three_cubes_on_the_table():
    moves, state = W.plan_word(stacks("G", "U", "Y", "W"), "GUY", SPOTS)
    assert [m[0] for m in moves] == ["U", "G"] and state[2]["letters"] == ["Y", "U", "G"]


def test_a_cube_on_the_base_goes_to_a_free_spot_first():
    moves, state = W.plan_word(stacks("YG", "U"), "GUY", SPOTS)
    assert [m[0] for m in moves] == ["G", "U", "G"] and state[0]["letters"] == ["Y", "U", "G"]
    assert moves[0][2] == 2 and np.allclose(state[2]["xy"], SPOTS[0])  # G parked on the first spot, then taken again


def test_the_base_inside_a_stack_moves_to_a_spot():
    moves, state = W.plan_word(stacks("YW", "U", "G"), "GUY", SPOTS)
    # W off Y (spot), then Y is on the table already: no need to move it
    assert [m[0] for m in moves] == ["W", "U", "G"] and state[0]["letters"] == ["Y", "U", "G"]
    moves, state = W.plan_word(stacks("WY", "U", "G"), "GUY", SPOTS)
    assert [m[0] for m in moves] == ["Y", "U", "G"] and ["Y", "U", "G"] in tower_after(moves, state)


def test_what_stands_right_is_kept():
    assert W.plan_word(stacks("YUG", "W"), "GUY", SPOTS)[0] == []
    moves, state = W.plan_word(stacks("YUW", "G"), "GUY", SPOTS)
    assert [m[0] for m in moves] == ["W", "G"] and state[0]["letters"] == ["Y", "U", "G"]


def test_spots_keep_their_distance():
    st = stacks("G", "U", "Y")
    st.append({"xy": SPOTS[0], "yaw": 0.0, "letters": ["W"]})
    xy = W.free_spot([dict(s, xy=np.asarray(s["xy"])) for s in st], SPOTS)
    assert np.linalg.norm(xy - np.asarray(SPOTS[0])) >= W.SPOT_CLEARANCE_M


@pytest.mark.parametrize("word, problem", [("GUX", "no cube"), ("GUG", "twice")])
def test_impossible_words(word, problem):
    with pytest.raises(ValueError, match=problem):
        W.plan_word(stacks("G", "U", "Y"), word, SPOTS)


def test_reach_problems_name_the_far_stack():
    state = [{"xy": np.array([0.40, -0.20]), "letters": ["Y"]}, {"xy": np.array([0.632, -0.379]), "letters": ["U"]}]
    problems = W.reach_problems([("U", 1, 0)], state, lambda k: state[k]["letters"][0])
    assert len(problems) == 1 and problems[0].startswith("U is 74 cm")
    assert W.reach_problems([("Y", 0, 0)], state, str) == []


def test_on_table():
    corner, yaw, size = (0.1691, -0.0664), -0.0386, (1.0, 0.6)
    from gr_blocks_ros.tools.table_calibrate import table_xy
    assert W.on_table(table_xy(corner, yaw, 0.30, 0.30), corner, yaw, size)
    assert not W.on_table(table_xy(corner, yaw, -0.06, 0.25), corner, yaw, size)  # beside the table, the arm's side
    assert not W.on_table(table_xy(corner, yaw, 0.30, 0.61), corner, yaw, size)


def test_quarter_turn_stays_in_reach_and_keeps_the_square():
    import math
    from gr_blocks_ros.tools.grasp_test import grasp_roll
    for deg in (-45, -44, -10, 0, 0.1, 30, 45):
        r = math.radians(deg)
        r2 = W.quarter_turn(r)
        assert abs(abs(r2 - r) - math.pi / 2) < 1e-9 and -3 * math.pi / 4 < r2 <= 3 * math.pi / 4 + 1e-9
        # the cube squared at r2 has the same turn (mod 90) as at r, and grasp_roll gives the hand back
        assert abs(W.squared_yaw(r2) - W.squared_yaw(r)) < 1e-9 or abs(abs(W.squared_yaw(r2) - W.squared_yaw(r)) - math.pi / 2) < 1e-9
    for deg in (-44, -10, 0, 30):
        assert abs(grasp_roll(W.squared_yaw(math.radians(deg))) - math.radians(deg)) < 1e-9


def test_near_roll_turns_the_wrist_at_most_45_deg():
    import math
    for roll in (-0.7, -0.1, 0.0, 0.5, 0.78):
        for ref in (-2.3, -1.2, 0.0, 0.9, 2.2):
            r = W.near_roll(roll, ref)
            assert abs(r - ref) <= math.pi / 4 + 1e-9 or abs(r) > 3 * math.pi / 4 - math.pi / 2
            assert abs(((r - roll) / (math.pi / 2)) - round((r - roll) / (math.pi / 2))) < 1e-9
            assert abs(r) <= 3 * math.pi / 4 + 1e-9

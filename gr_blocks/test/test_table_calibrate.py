"""The table calibration (board at corner C + a touch), the measured table in Geometry, and the config's calibration layer
(no ROS): python3 -m pytest gr_blocks/test/test_table_calibrate.py"""
import json
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gr_blocks_ros import config as C  # noqa: E402
from gr_blocks_ros.cubes.geometry import Geometry  # noqa: E402
from gr_blocks_ros.tools import charuco_board as cb  # noqa: E402
from gr_blocks_ros.tools import table_calibrate as T  # noqa: E402

PARENT = os.path.join(os.path.dirname(__file__), "..", "config", "gr_blocks.json")
K = np.array([[910.0, 0, 640.0], [0, 910.0, 360.0], [0, 0, 1]])  # a 1280 x 720 camera
D = np.zeros(5)


def measured_cfg(corner=(0.10, -0.10), yaw_deg=2.0, z=-0.081, size=(1.00, 0.60)):
    cfg = C.resolve(parent=PARENT)
    cfg["table"] = dict(cfg["table"], size=list(size), pose={"corner": list(corner), "yaw_deg": yaw_deg, "z": z})
    return cfg


# ---- the board's frame, as printed ----
def test_board_frame_on_the_page():
    """OpenCV's board frame: origin at the squares' outer top-left corner, x to the right, y down the page, as the
    docstring of charuco_board says (table_from_board relies on it)."""
    page = np.array(cb.page())
    cc, ci = cb.detect(page)
    assert cc is not None and len(cc) == (cb.SQUARES_X - 1) * (cb.SQUARES_Y - 1)
    px_per_m = cb.DPI / 0.0254
    origin = np.array(cb.PAGE_MARGIN_MM) / 1000 * px_per_m  # page pixels of the squares' top-left corner
    for corner, i in zip(cc.reshape(-1, 2), ci.ravel()):
        obj = cb.board().chessboardCorners[i]
        assert corner == pytest.approx(origin + obj[:2] * px_per_m, abs=3.0)  # x right, y down, in m
        assert obj[2] == 0


# ---- a synthetic camera looking down at the board in corner C ----
def board_in_base(g, offset, plate, page_up="out"):
    """The board's pose with the squares' nearest corner `offset` (along, across) from C."""
    u = np.array([math.cos(g.table_yaw), math.sin(g.table_yaw), 0.0])
    v = np.array([math.sin(g.table_yaw), -math.cos(g.table_yaw), 0.0])
    nearest = np.array([*g.table_point(*offset), g.table_z + plate])
    Tb = np.eye(4)
    if page_up == "out":  # page right along the long side, page down across
        Tb[:3, :3], Tb[:3, 3] = np.column_stack([u, v, [0, 0, -1]]), nearest
    else:  # page up along the long side: page right across, page down toward C
        Tb[:3, :3] = np.column_stack([v, -u, [0, 0, -1]])
        Tb[:3, 3] = nearest + cb.SQUARES_Y * cb.SQUARE_M * u  # the origin is the squares' top-left, far from C
    return Tb


def camera_above(point, yaw, height):
    """A camera looking straight down from `height` above `point`, its image x turned by `yaw` about z."""
    c, s = math.cos(yaw), math.sin(yaw)
    Tc = np.eye(4)
    Tc[:3, :3] = np.column_stack([[s, -c, 0], [-c, -s, 0], [0, 0, -1]])  # x, y, z of the camera in base_link
    Tc[:3, 3] = [point[0], point[1], point[2] + height]
    return Tc


def render(T_cam_board, size=(1280, 720)):
    """The board as the camera sees it: the drawn board (no margin) warped by K [r1 r2 t]."""
    s = 2000.0  # drawn pixels per m
    w, h = cb.SQUARES_X * cb.SQUARE_M, cb.SQUARES_Y * cb.SQUARE_M
    drawn = cb.board().draw((int(w * s), int(h * s)), marginSize=0, borderBits=1)
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ np.diag([1 / s, 1 / s, 1])
    return cv2.warpPerspective(drawn, H, size, flags=cv2.INTER_AREA, borderValue=255)


@pytest.mark.parametrize("page_up", T.PAGE_UP)
@pytest.mark.parametrize("yaw_deg", [0.0, 4.0, -9.0])
def test_board_gives_the_corner_and_yaw(yaw_deg, page_up):
    g = Geometry(measured_cfg(yaw_deg=yaw_deg))
    offset, plate = T.default_offset(page_up), 0.003
    Tb = board_in_base(g, offset, plate, page_up)
    centre = Tb[:3, 3] + Tb[:3, :3] @ [cb.SQUARES_X * cb.SQUARE_M / 2, cb.SQUARES_Y * cb.SQUARE_M / 2, 0]
    Tc = camera_above(centre + [0.01, -0.02, 0], math.radians(yaw_deg + 3), 0.45)  # not exactly over it, turned a bit
    result = cb.pose(render(np.linalg.inv(Tc) @ Tb), K, D)
    assert result is not None
    T_cam_board, n, rms = result
    assert n == (cb.SQUARES_X - 1) * (cb.SQUARES_Y - 1) and rms < 0.5
    corner, yaw, board_z = T.table_from_board(Tc @ T_cam_board, offset, page_up)
    assert corner == pytest.approx([0.10, -0.10], abs=0.0015)  # 1.5 mm
    assert math.degrees(yaw) == pytest.approx(yaw_deg, abs=0.2)
    assert board_z == pytest.approx(g.table_z + plate, abs=0.002)


def test_upside_down_board_is_refused():
    Tb = np.eye(4)  # board z up: the page face down, or a bad pose
    with pytest.raises(ValueError, match="straight down"):
        T.table_from_board(Tb, (0.005, 0.012))


def test_median_pose_ignores_an_outlier():
    base = np.eye(4)
    poses = [base.copy() for _ in range(5)]
    poses[2][:3, 3] = [0.05, 0, 0]
    Tm, spread = T.median_pose(poses)
    assert Tm[:3, 3] == pytest.approx([0, 0, 0]) and spread == pytest.approx(0.05)
    assert Tm[:3, :3] == pytest.approx(np.eye(3))


def test_matrix_from_quaternion():
    q = (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # 90 deg about z
    assert T.matrix([1, 2, 3], q)[:3, :3] @ [1, 0, 0] == pytest.approx([0, 1, 0])


@pytest.mark.parametrize("toward", [(1, 0), (0, -1), (math.cos(0.3), math.sin(0.3))])
def test_roll_puts_closing_axis_across(toward):
    """Straight down, the closing axis at roll r is (cos r, -sin r, 0): perpendicular to `toward`."""
    r = T.roll_for(toward)
    assert abs(np.array([math.cos(r), -math.sin(r)]) @ np.asarray(toward, float)) < 1e-9


# ---- Geometry with a measured table ----
def test_table_point_and_box():
    g = Geometry(measured_cfg(yaw_deg=90.0))  # long side along +y: across (to the robot's right) is then +x
    assert g.table_point(0.5, 0.0) == pytest.approx((0.10, 0.40))
    assert g.table_point(0.0, 0.3) == pytest.approx((0.40, -0.10))
    size, center = g.table_box()
    assert center == pytest.approx((0.40, 0.40, -0.081 - 0.15))
    assert size == pytest.approx((1.00, 0.60, 0.30)) and g.table_yaw == pytest.approx(math.pi / 2)
    assert g.level(0) == pytest.approx(-0.081 + 0.0225 + 0.0005)  # cubes rest on the measured top


def test_measured_table_uses_the_arm_table_box():
    g = Geometry(measured_cfg())
    size, center = g.ramp_box()
    assert size == pytest.approx((0.80, 0.80, 1.0)) and center[:2] == pytest.approx((-0.254, 0.0))
    assert center[2] + size[2] / 2 == pytest.approx(-0.002)  # its top at z = 0 (less TABLE_GAP)


def test_unmeasured_table_is_unchanged():
    g = Geometry(C.resolve(parent=PARENT))
    assert g.table_corner is None and g.table_yaw == 0.0 and g.table_z == -0.08
    with pytest.raises(ValueError):
        g.table_point(0, 0)


# ---- the config's calibration layer ----
def write_table(folder, name, corner):
    os.makedirs(folder / "table", exist_ok=True)
    record = T.calibration_record({"corner": corner, "yaw_deg": 0.0, "z": -0.08}, (1.0, 0.6), {"tip_m": 0.2})
    (folder / "table" / name).write_text(json.dumps(record))


def test_newest_table_file_merged_in_real_only(empty_calibration_dir):
    write_table(empty_calibration_dir, "2026-11-30_090000.json", [0.5, -0.5])
    write_table(empty_calibration_dir, "2026-12-01_090000.json", [0.1, -0.1])
    real = C.resolve(overrides=["mode=real"], parent=PARENT)
    assert real["table"]["pose"]["corner"] == [0.1, -0.1] and real["table"]["size"] == [1.0, 0.6]
    assert real[C.RESOLVED]["calibration"]["table"].endswith("2026-12-01_090000.json")
    sim = C.resolve(parent=PARENT)
    assert sim["table"]["pose"] is None and "calibration" not in sim[C.RESOLVED]


def test_override_beats_calibration(empty_calibration_dir):
    write_table(empty_calibration_dir, "2026-12-01_090000.json", [0.1, -0.1])
    cfg = C.resolve(overrides=["mode=real", 'table.pose={"corner": [0.2, -0.2], "yaw_deg": 0, "z": -0.08}'], parent=PARENT)
    assert cfg["table"]["pose"]["corner"] == [0.2, -0.2]


def test_write_record(empty_calibration_dir):
    path = T.write_record("table", T.calibration_record({"corner": [0.1, -0.1], "yaw_deg": 1.0, "z": -0.08}, (1.0, 0.6),
                                                        {}), str(empty_calibration_dir))
    assert os.path.dirname(path).endswith("table")
    assert C.resolve(overrides=["mode=real"], parent=PARENT)["table"]["pose"]["yaw_deg"] == 1.0


@pytest.mark.parametrize("roll_deg", [0.0, -90.0, 37.0])
def test_gaze_tip_puts_the_camera_over_the_point(roll_deg):
    """The end effector at gaze_tip (+ tip_m up), pointing down with `roll`: the camera, at its fixed offset in
    end_effector_link, is right above the asked point."""
    from gr_blocks_ros.arm.gr_arm import _aim_quaternion
    roll, p_cam, tip_m = math.radians(roll_deg), np.array([0.0, 0.056, -0.003]), 0.2167
    want = np.array([0.25, -0.24, 0.42])
    tip = T.gaze_tip(want, roll, p_cam, tip_m)
    ee = tip - tip_m * T.DOWN
    R = T.matrix([0, 0, 0], _aim_quaternion(ee, ee + T.DOWN, roll))[:3, :3]
    assert (ee + R @ p_cam)[:2] == pytest.approx(want[:2], abs=1e-9)
    assert tip[2] == want[2]


def test_save_view_draws_and_writes(tmp_path):
    """The saved view of a synthetic board: written, and the board found."""
    g = Geometry(measured_cfg(yaw_deg=0.0))
    offset = [v / 1000 for v in cb.PAGE_MARGIN_MM]
    Tb = board_in_base(g, offset, 0.0)
    centre = Tb[:3, 3] + Tb[:3, :3] @ [0.1, 0.125, 0]
    gray = render(np.linalg.inv(camera_above(centre, 0.0, 0.40)) @ Tb)
    path = T.save_view(gray, K, D, str(tmp_path))
    img = cv2.imread(path)
    assert img is not None and img.shape[:2] == gray.shape


def test_default_offsets_are_the_page_margins():
    assert T.default_offset("along") == pytest.approx((0.035, 0.005))  # bottom and left margins
    assert T.default_offset("out") == pytest.approx((0.012, 0.005))  # top and left margins


def test_the_run_of_2026_12_02_with_the_real_layout():
    """The board pose of that run (rebuilt from its printout: corner (0.4013, -0.0508), yaw -92.605 deg, read with
    page_up "out" and offset (0.0065, 0.0115)) read with the real layout: C near the taped (0.12, -0.065), yaw -2.6."""
    yaw = math.radians(-92.605)
    bx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    by = np.array([-bx[1], bx[0], 0.0]) * -1  # board z down: y = z x x
    origin = np.array([0.4013, -0.0508, -0.08]) + 0.0065 * bx + 0.0115 * np.array([math.sin(yaw), -math.cos(yaw), 0])
    Tb = np.eye(4)
    Tb[:3, :3], Tb[:3, 3] = np.column_stack([bx, by, [0, 0, -1]]), origin
    assert np.cross(bx, by) == pytest.approx([0, 0, -1])
    corner, yaw2, _ = T.table_from_board(Tb, T.default_offset("along"), "along")
    assert math.degrees(yaw2) == pytest.approx(-2.6, abs=0.05)
    assert corner == pytest.approx([0.105, -0.039], abs=0.002)
    assert np.linalg.norm(corner - [0.12, -0.065]) < 0.035  # the tape measure, within the suspect intrinsics' error


# ---- step 4: the corner touch ----
@pytest.mark.parametrize("yaw_deg", [0.0, -1.88, 30.0])
def test_corner_difference_in_the_table_axes(yaw_deg):
    """A point 20 mm along the long side and 7 mm across into the table from C reads (0.020, 0.007), at any yaw."""
    yaw = math.radians(yaw_deg)
    corner = np.array([0.1234, -0.0387])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([math.sin(yaw), -math.cos(yaw)])
    along, across = T.corner_difference(corner + 0.020 * u + 0.007 * v, corner, yaw)
    assert (along, across) == pytest.approx((0.020, 0.007), abs=1e-9)


def test_corner_difference_of_the_tape_against_the_run_of_2026_12_08():
    """At yaw 0 along = +x and across = -y: the tape's C (0.12, -0.065) is 26 mm across from the board's C."""
    along, across = T.corner_difference([0.12, -0.065], [0.1234, -0.0387], 0.0)
    assert along == pytest.approx(-0.0034) and across == pytest.approx(0.0263)


def test_newest_table_record(empty_calibration_dir):
    assert T.newest_table_record() == (None, None)
    write_table(empty_calibration_dir, "2026-12-01_090000.json", [0.5, -0.5])
    write_table(empty_calibration_dir, "2026-12-08_114658.json", [0.1234, -0.0387])
    path, record = T.newest_table_record()
    assert path.endswith("2026-12-08_114658.json")
    assert record["config"]["table"]["pose"]["corner"] == [0.1234, -0.0387] and record["measured"]["tip_m"] == 0.2


def test_check_points_are_inner_corners_clear_of_the_arm_table():
    """Page up along: 2 squares in from the squares' nearest corner (35, 5 mm), and the farthest inner corner (4 squares
    along, 3 across); both beyond the arm table's edge (x 0.146) with the corner of 2026-12-08."""
    points = T.check_points(T.default_offset("along"), "along")
    assert points == [pytest.approx((0.135, 0.105)), pytest.approx((0.235, 0.155))]
    for along, across in points:
        assert T.table_xy([0.1234, -0.0387], math.radians(-1.88), along, across)[0] > 0.146 + 0.04


@pytest.mark.parametrize("yaw_deg", [0.0, -1.88, 25.0])
def test_pose_from_touches_gives_back_the_table(yaw_deg):
    corner, yaw = np.array([0.12, -0.065]), math.radians(yaw_deg)
    points = T.check_points(T.default_offset("along"), "along")
    touched = [T.table_xy(corner, yaw, a, c) for a, c in points]
    c2, yaw2 = T.pose_from_touches(points, touched)
    assert c2 == pytest.approx(corner, abs=1e-9) and yaw2 == pytest.approx(yaw, abs=1e-9)


def test_table_xy_matches_geometry():
    g = Geometry(measured_cfg(corner=(0.10, -0.10), yaw_deg=2.0))
    assert T.table_xy([0.10, -0.10], math.radians(2.0), 0.3, 0.2) == pytest.approx(g.table_point(0.3, 0.2))


def test_record_from_checks_keeps_tip_and_z_and_is_merged(empty_calibration_dir):
    old = T.calibration_record({"corner": [0.1234, -0.0387], "yaw_deg": -1.881, "z": -0.0599}, (1.0, 0.6),
                               {"tip_m": 0.21694})
    check = {"points": [], "corner": [0.1177, -0.0401], "yaw_deg": -2.04}
    new = T.record_from_checks(old, "/x/2026-12-08_114658.json", check)
    assert new["config"]["table"]["pose"] == {"corner": [0.1177, -0.0401], "yaw_deg": -2.04, "z": -0.0599}
    assert new["config"]["table"]["size"] == [1.0, 0.6] and new["measured"]["tip_m"] == 0.21694
    T.write_record("table", new, str(empty_calibration_dir))
    cfg = C.resolve(overrides=["mode=real"], parent=PARENT)
    assert cfg["table"]["pose"]["corner"] == [0.1177, -0.0401] and cfg["table"]["pose"]["yaw_deg"] == -2.04
    path, record = T.newest_table_record()  # a later --check-only finds the fingertip length in it
    assert record["measured"]["tip_m"] == 0.21694


@pytest.mark.parametrize("point, ok", [((0.3, 0.2), True), ((0.0, 0.0), True), ((1.0, 0.6), True),
                                       ((-0.01, 0.2), False), ((0.3, 0.61), False), ((1.2, 0.1), False)])
def test_touch_point_must_be_on_the_table(point, ok):
    assert (T.touch_point_problem(*point, (1.0, 0.6)) is None) == ok


# ---- the jog limit ----
def test_jog_limit():
    tip = np.array([0.3, -0.2, -0.057])  # 3 mm above the table top at -0.060
    assert T.jog_problem(tip, np.array([0, 0, -0.005]), -0.060) is None  # to 2 mm below: allowed (limit 3)
    assert T.jog_problem(tip, np.array([0, 0, -0.006]), -0.060) is None  # exactly at the limit
    refused = T.jog_problem(tip, np.array([0, 0, -0.029]), -0.060)  # the z- 29 of 2026-12-08
    assert refused and "26.0 mm below" in refused and "at most z- 6.0" in refused
    assert "smallest step" in T.jog_problem(np.array([0, 0, -0.0625]), np.array([0, 0, -0.001]), -0.060)
    assert T.jog_problem(tip, np.array([0, 0, -0.020]), -0.060, T.TOP_BELOW_M) is None  # the top touch: 17 mm under ok
    assert T.jog_problem(tip, np.array([0.05, 0, 0]), -0.060) is None  # sideways
    assert T.jog_problem(np.array([0, 0, -0.065]), np.array([0, 0, 0.002]), -0.060) is None  # up is always allowed


class _FakeArm:
    def __init__(self, ee):
        self.ee = np.array(ee, float)
        self.moves = []

    def ee_pose(self):
        return self.ee.copy(), None

    def move_ik(self, ee, **kw):
        self.ee = np.array(ee, float)
        self.moves.append(self.ee.copy())
        return type("Done", (), {"wait": lambda self: None})()


def test_touch_refuses_a_jog_into_the_table(monkeypatch, capsys):
    from gr_blocks_ros.experiments import experiment_base as eb
    answers = iter(["z- 28", "z- 29", "z- 1", "touch"])  # no Enter: the arm goes down by itself
    monkeypatch.setattr(eb, "read_line", lambda prompt: next(answers))
    e = type("E", (), {"TARGET_DURATION": 1.0, "MIN_MOVE_DURATION": 1.0, "TRANSIT_SPEED": 0.1})()
    e.arm = _FakeArm([0.3, -0.2, 0.3])
    t = T.Toucher(e)
    t.tip_m = 0.217
    tip = t.touch("test", [0.3, -0.2, -0.060], 0.09)
    assert "refused" in capsys.readouterr().out
    assert tip[2] == pytest.approx(-0.060 + 0.030 - 0.028 - 0.001)  # the z- 29 was not made
    assert min(m[2] for m in e.arm.moves) - 0.217 >= -0.060 - T.JOG_BELOW_M - 1e-9


def test_touch_q_goes_up_then_stops(monkeypatch):
    from gr_blocks_ros.experiments import experiment_base as eb
    answers = iter(["z- 10", "q"])
    monkeypatch.setattr(eb, "read_line", lambda prompt: next(answers))
    e = type("E", (), {"TARGET_DURATION": 1.0, "MIN_MOVE_DURATION": 1.0, "TRANSIT_SPEED": 0.1})()
    e.arm = _FakeArm([0.3, -0.2, 0.3])
    t = T.Toucher(e)
    t.tip_m = 0.217
    with pytest.raises(KeyboardInterrupt):
        t.touch("test", [0.3, -0.2, -0.060], 0.09)
    assert e.arm.ee[2] - 0.217 == pytest.approx(0.09)  # up at above_z before stopping


def test_final_pose_takes_the_touches_when_there_are_two():
    check = {"points": [], "corner": [0.1077, -0.0339], "yaw_deg": -3.30}
    pose, source = T.final_pose(np.array([0.0998, -0.0221]), math.radians(-2.83), -0.06823, check)
    assert source == "touch_check" and pose == {"corner": [0.1077, -0.0339], "yaw_deg": -3.30, "z": -0.0682}
    pose, source = T.final_pose(np.array([0.0998, -0.0221]), math.radians(-2.83), -0.06823, None)
    assert source == "board" and pose["corner"] == [0.0998, -0.0221] and pose["yaw_deg"] == pytest.approx(-2.83)


# ---- --edges: the finger corner on the edge marks ----
@pytest.mark.parametrize("yaw_deg", [0.0, -3.01, 15.0])
def test_pose_from_edges_gives_back_the_table(yaw_deg):
    corner, yaw = np.array([0.12, -0.05]), math.radians(yaw_deg)
    corners = [T.table_xy(corner, yaw, m, 0.0) for m in T.EDGE_MARKS]
    c2, yaw2 = T.pose_from_edges(T.EDGE_MARKS, corners)
    assert c2 == pytest.approx(corner, abs=1e-9) and yaw2 == pytest.approx(yaw, abs=1e-9)


def test_touch_keeps_the_roll_and_stops_at_the_target(monkeypatch):
    from gr_blocks_ros.experiments import experiment_base as eb
    answers = iter(["y- 20", "touch"])
    monkeypatch.setattr(eb, "read_line", lambda prompt: next(answers))
    rolls = []
    e = type("E", (), {"TARGET_DURATION": 1.0, "MIN_MOVE_DURATION": 1.0, "TRANSIT_SPEED": 0.1})()
    e.arm = _FakeArm([0.3, 0.0, 0.3])
    original = e.arm.move_ik
    e.arm.move_ik = lambda ee, **kw: (rolls.append(kw["roll"]), original(ee, **kw))[1]
    t = T.Toucher(e)
    t.tip_m = 0.217
    tip = t.touch("edge", [0.3, 0.0, -0.070], -0.065 + 0.15, roll=0.3, approach_m=0.0)
    assert rolls and all(r == 0.3 for r in rolls)  # above, down, the jog and up: all with the roll
    assert tip == pytest.approx([0.3, -0.020, -0.070])  # down to the target itself (no 3 cm approach)


@pytest.mark.parametrize("yaw_deg", [0.0, -2.7, 15.0])
def test_shift_to_plus_moves_c_and_keeps_the_yaw(yaw_deg):
    yaw = math.radians(yaw_deg)
    corner = np.array([0.1627, -0.0423])
    true_corner = T.table_xy(corner, yaw, 0.0046, 0.0186)  # the table 4.6 mm along and 18.6 mm across from the edges'
    touched = T.table_xy(true_corner, yaw, *T.PLUS_MARK)
    c3, (da, dc) = T.shift_to_plus(corner, yaw, T.PLUS_MARK, touched)
    assert np.allclose(c3, true_corner, atol=1e-9)
    assert da == pytest.approx(0.0046) and dc == pytest.approx(0.0186)
    assert np.allclose(T.table_xy(c3, yaw, *T.PLUS_MARK), touched, atol=1e-9)


def test_the_plus_of_2026_12_09_against_the_edges():
    """The run of 2026-12-09: the edges' C (0.1627, -0.0423), yaw -2.70; the plus touched at (0.4519, -0.3749)."""
    c3, (da, dc) = T.shift_to_plus((0.1627, -0.0423), math.radians(-2.702), T.PLUS_MARK, (0.4519, -0.3749))
    assert da * 1000 == pytest.approx(4.6, abs=0.2) and dc * 1000 == pytest.approx(18.6, abs=0.2)

"""Daily calibration of the work table: the ChArUco board at corner C (wrist camera) for the corner and the yaw, a touch for
the height (gr_blocks.launch.py and kinova_vision running, mode real):

    python3 -m gr_blocks_ros.tools.table_calibrate [--no-board | --edges | --check-only [--write] | --touch-at ALONG ACROSS] [--size 1.00 0.60] [--page-up along|out]
                                                   [--board-offset ALONG ACROSS] [--plate-mm 3] [key=value ...]

--no-board: only the touches (steps 1 and 3); the corner and the yaw stay those of the previous calibration (or of the
first day's guess). For testing the touches without the wrist camera.
--edges: no camera, no board: steps 1 and 3, then the fingertips' centre over the work table's long edge on C's side
at EDGE_MARKS (marked on the edge, m from C): the arm comes down by itself, you jog until, seen along the edge, the
edge cuts the fingertips' 27 mm side in half (and the seam is on the mark), a mm above the top, and type touch. The two
points give the edge's line (yaw) and C (the first mark minus its distance along the line); written with z from the top
touch. Then the plus at PLUS_MARK (drawn on the table): its fingertips'-centre touch moves C so the plus is exact,
the yaw stays the edges' (s = keep the edges' C). (Until 2026-12-08 a finger corner touched the edge's side, with the corner's offset from the centre: the offset
was wrong by about 8 mm, so the centre over the edge now, no finger dimensions, no pushing.)
--check-only: only step 4 (no camera needed; the board stays in place), against the newest table calibration: its
fingertip length, corner and yaw; prints the differences and writes nothing, unless --write: then a new table
calibration with the corner and yaw from the touches (the fingertip length and z kept from the newest one).
--touch-at ALONG ACROSS (m, from C; repeat it for more points): only touch those points of the table, like step 4
(jog, touch), against the newest table calibration; prints where the fingertip is, writes nothing. The arm does not
reach everywhere: nearer than NEAR_WARN_M to the base, joint 4 comes to its limit (fake arm).

The work table stands apart from the arm and moves, so each day starts with this.

Before: lay the board (gr_blocks_ros.tools.charuco_board) face up in corner C, two page edges on the table's edges at C:
  --page-up along (default): the page's top points along the long side, away from C; its bottom-left corner at C (the
                 squares' nearest corner is then 35 mm along and 5 mm across from C: the page's bottom and left margins),
  --page-up out: the page's top points out of the table across the long edge; its top-left corner at C (12 mm, 5 mm).
--board-offset ALONG ACROSS (m): from C to the squares' nearest corner, if not the page margins. Take the board away after.

Steps (the gripper closed, pointing straight down):
  1. tip    touch the top of the arm's own table at ARM_TABLE_TOUCH (z = 0: the base stands on it): the fingertip's
            distance from end_effector_link (tip_m),
  2. board  the arm looks down at the board from GAZE_HEIGHT_M (the camera moved over the board's centre), reads it in
            FRAMES images: the corner C and the yaw,
  3. top    touch the work table at TOP_TOUCHES (from today's corner): its height z,
  4. check  (optional, s = skip) put the fingertips' centre on two inner checker corners (where two black squares
            meet; CHECK_SQUARES from the squares' corner nearest C, and the one farthest from it), a mm above the
            board: where they really are, without the camera. Corner C itself cannot be touched: it lies under the
            arm table's edge (x < 0.146). Prints each point's difference from the board's prediction and the corner
            and yaw the two touches give (same page margins). With both touches the written corner and yaw are the
            touches' (the board's are kept under "measured"): the board is only precise within a run, not accurate
            (its C was 7-14 mm off the touches, differently in each run, 2026-12-08); s at a check point: the board's.
For each touch the arm goes above the point and straight on down to CLEARANCE_M above the expected contact (no
prompt: since 2026-12-08), then takes jog commands until you type `touch` (s = skip the point, q = stop the run; both
go straight up first):
x+ x- y+ y- z+ z-  move JOG_MM along that base_link axis (or the mm given: z- 1), like gr_blocks_ros.tools.calibrate.
A jog that would put the fingertip more than JOG_BELOW_M below the expected contact is refused (the jogs ignore the
table: on 2026-12-08 a z- 29 too many pressed the fingertip 27 mm into the table); TOP_BELOW_M for the top touch, whose
expected height is only the previous calibration's. The tip touch starts from the newest
calibration's fingertip length (TIP_GUESS_M the first time), so its limit is right too.

Maths (base_link): tip = ee - tip_m * z. T_base_board = T_base_camera (TF at the image) . T_camera_board (solvePnP on the
ChArUco corners). Board z = down; page up along: u = -board y, v = board x, the squares' nearest corner = origin +
5 squares * board y; page up out: u = board x, v = board y, the nearest corner = origin. yaw = atan2(u_y, u_x);
C = nearest corner - offset_along * u - offset_across * v. z = the mean of the top touches. Check: the board's
surface should be at z + the plate's thickness; the difference is printed (a large one: the camera's intrinsics or its
mounting in the URDF are off).

Result: calibration/table/<YYYY-MM-DD_HHMMSS>.json (gr_blocks_ros.config.calibration_dir()) with
{"config": {"table": {"size", "pose": {"corner", "yaw_deg", "z"}}}, "measured": {...}}; the config merges the newest one in
mode real. The first day (no calibration yet) asks for a rough guess of the table's pose.
"""
import argparse
import json
import math
import os
import time

import numpy as np

REAL_TABLE_SIZE = (1.00, 0.60)  # m, the work table (length along its long side, width)
ARM_TABLE_TOUCH = (0.0, 0.35)  # (x, y) m in base_link: on the arm's own table beside the base, on its left (the table ends at
# x = 0.146, y = 0.40). Not closer to the base: at (0, 0.25) joint 4 comes within 6 deg of its limit at the touch (fake arm)
OBSERVE_CHECK_M = 0.02  # after the return to observe, the end effector must be this close to the observe pose
TOP_TOUCHES = ((0.35, 0.15),)  # (along, across) m from C, clear of the board
GAZE_HEIGHT_M = 0.50  # m, the camera above the table top when reading the board
PLANNED_MOVE_S = 8.0  # s, every planned (joint-space) move of this tool, including the moves to observe (15 s until 2026-12-09; 4 s shook the arm, 2026-12-02)
VIEW_DIR = "/tmp/gr_blocks_logs/table"  # the camera's view over the board is saved here (board_<time>.png)
SETTLE_S = 15.0  # s, wait over the board before the images: the arm shakes for a while after the move (2026-12-02)
FRAMES = 15  # images read; the pose is their median
MIN_FRAMES = 8  # fewer images with the board: give up
MAX_RMS_PX = 1.5  # an image whose reprojection error is above this is not used
CAMERA_TOPIC = "/camera/color/image_raw"  # kinova_vision.launch.py's defaults
CAMERA_INFO_TOPIC = "/camera/color/camera_info"
PLATE_MM = 3.0  # the board's plate: its surface is this much above the table top
CLEARANCE_M = 0.03  # m, the approach stops this far above the expected contact
ABOVE_M = 0.15  # m, above the table top for the moves between touches
TIP_GUESS_M = 0.195  # m, end_effector_link to the closed fingertips, when no calibration has measured it yet
JOG_BELOW_M = 0.003  # m, a jog may not take the fingertip further below the expected contact than this (a known surface)
TOP_BELOW_M = 0.020  # m, the same for the top touch: its expected height is the previous calibration's, and the table
# may have moved since (2026-12-08: the real top was >= 5 mm under it, and the 3 mm limit stopped the touch)
CAL_BELOW_M = JOG_BELOW_M + 0.005  # m, the same for the full calibration's tip and edge touches (5 mm more, asked
# 2026-12-09: at the 500 mm edge mark the 3 mm limit stopped the fingertip 1.5 mm under the top measured at (350, 150))
BOARD_DOWN_DEG = 10.0  # the board's z must be within this of straight down (else: wrong side up, or a bad pose)
BOARD_CHECK_MM = 5.0  # board surface vs touched top + plate: a difference above this is reported
DOWN = np.array([0.0, 0.0, -1.0])


# ================= the maths (no ROS) =================
def roll_for(toward):
    """Roll about the (straight down) approach that puts the closing axis perpendicular to `toward` (horizontal).
    gr_arm._aim_quaternion's closing axis at roll 0 is +x; turning by roll about -z gives (cos roll, -sin roll)."""
    return math.atan2(-toward[0], -toward[1])


def tip_position(ee, tip_m):
    """The fingertip (base_link) for the end effector at `ee`, pointing straight down."""
    return np.asarray(ee, float) + tip_m * DOWN


def matrix(position, quaternion):
    """4 x 4 transform from a position and a quaternion (x, y, z, w)."""
    x, y, z, w = quaternion
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = position
    return T


def median_pose(poses):
    """A robust mean of 4 x 4 poses: the median position, the rotation closest to the mean rotation matrix. Also returns
    the largest distance of a position from the median (m), the spread."""
    P = np.array([T[:3, 3] for T in poses])
    U, _, Vt = np.linalg.svd(np.mean([T[:3, :3] for T in poses], axis=0))
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T[:3, 3] = np.median(P, axis=0)
    return T, float(np.max(np.linalg.norm(P - T[:3, 3], axis=1)))


PAGE_UP = ("along", "out")  # how the page lies at C (module doc)


def default_offset(page_up):
    """(along, across) m from C to the squares' nearest corner when two page edges lie on the table's edges at C."""
    from gr_blocks_ros.tools import charuco_board as cb
    left, top = (v / 1000 for v in cb.PAGE_MARGIN_MM)
    bottom = cb.PAGE_MM[1] / 1000 - top - cb.SQUARES_Y * cb.SQUARE_M
    return (bottom, left) if page_up == "along" else (top, left)


def board_extent(page_up):
    """(along, across) m that the squares cover on the table."""
    from gr_blocks_ros.tools import charuco_board as cb
    w, h = cb.SQUARES_X * cb.SQUARE_M, cb.SQUARES_Y * cb.SQUARE_M  # page right, page down
    return (h, w) if page_up == "along" else (w, h)


def table_from_board(T_base_board, offset, page_up="along"):
    """(corner (x, y), yaw rad, board surface z) of the table from the board's pose in base_link; offset = (along,
    across) m from C to the squares' nearest corner; page_up: how the page lies (module doc). Raises ValueError if the
    board's z is not about straight down."""
    from gr_blocks_ros.tools import charuco_board as cb
    R, origin = T_base_board[:3, :3], T_base_board[:3, 3]
    down = math.degrees(math.acos(np.clip(-R[2, 2], -1.0, 1.0)))
    if down > BOARD_DOWN_DEG:
        raise ValueError(f"the board's z is {down:.1f} deg from straight down (> {BOARD_DOWN_DEG}): is it face up, "
                         "its page's top edge along the long side?")
    if page_up not in PAGE_UP:
        raise ValueError(f"page_up must be one of {PAGE_UP}, got {page_up!r}")
    bx, by = R[:2, 0], R[:2, 1]
    if page_up == "along":
        along, nearest = -by, origin[:2] + cb.SQUARES_Y * cb.SQUARE_M * by
    else:
        along, nearest = bx, origin[:2]
    yaw = math.atan2(along[1], along[0])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([math.sin(yaw), -math.cos(yaw)])
    corner = nearest - offset[0] * u - offset[1] * v
    return corner, yaw, float(origin[2])


CHECK_SQUARES = 2  # the near check point: this many squares along and across from the squares' corner nearest C


def check_points(offset, page_up="along"):
    """The two (along, across) m from C of step 4's inner checker corners: CHECK_SQUARES squares from the squares'
    nearest corner, and the inner corner farthest from C."""
    from gr_blocks_ros.tools import charuco_board as cb
    n_along, n_across = (round(v / cb.SQUARE_M) for v in board_extent(page_up))
    s = cb.SQUARE_M
    return [(offset[0] + CHECK_SQUARES * s, offset[1] + CHECK_SQUARES * s),
            (offset[0] + (n_along - 1) * s, offset[1] + (n_across - 1) * s)]


def table_xy(corner, yaw, along, across):
    """base_link (x, y) of the point (along, across) m from C (u along the long side, v across into the table)."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([math.sin(yaw), -math.cos(yaw)])
    return np.asarray(corner, float)[:2] + along * u + across * v


def pose_from_touches(points, touched):
    """(corner (x, y), yaw rad) of the table that puts the (along, across) `points` at the `touched` base (x, y): the
    yaw from the line between the first two, the corner the mean over all."""
    (a0, c0), (a1, c1) = points[0], points[1]
    d = np.asarray(touched[1], float)[:2] - np.asarray(touched[0], float)[:2]
    yaw = math.atan2(d[1], d[0]) - math.atan2(-(c1 - c0), a1 - a0)
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    corner = np.mean([np.asarray(p, float)[:2] - (table_xy((0, 0), yaw, a, c)) for (a, c), p in zip(points, touched)], axis=0)
    return corner, yaw


def corner_difference(touched_xy, corner, yaw):
    """(along, across) m from `corner` to `touched_xy` in the table's axes: u along the long side, v across into the
    table (as in table_from_board)."""
    d = np.asarray(touched_xy, float)[:2] - np.asarray(corner, float)[:2]
    return float(d @ [math.cos(yaw), math.sin(yaw)]), float(d @ [math.sin(yaw), -math.cos(yaw)])


def newest_table_record(folder=None):
    """(path, record) of the newest table calibration, or (None, None)."""
    from gr_blocks_ros import config
    path = config.calibration_files(folder).get("table")
    if path is None:
        return None, None
    with open(path) as f:
        return path, json.load(f)


EDGE_MARKS = (0.150, 0.500)  # m from C along the long edge, marked on the edge, for --edges
PLUS_MARK = (0.300, 0.300)  # (along, across) m from C: the plus drawn on the table, touched after the edges (--edges)
NEAR_WARN_M = 0.25  # m, a touch point nearer than this to the base axis: joint 4 at its limit (21 cm, fake arm 2026-12-08)


def touch_point_problem(along, across, size):
    """Why the table point (along, across) m from C cannot be touched (off the table), or None."""
    if not (0.0 <= along <= size[0] and 0.0 <= across <= size[1]):
        return f"({along}, {across}) is off the table (0..{size[0]} along, 0..{size[1]} across)"
    return None


def touch_points(t, pose, points, size):
    """--touch-at: your fingertip on each table point (along, across) m from C. Prints each touch."""
    corner, yaw, z = pose["corner"], math.radians(pose["yaw_deg"]), pose["z"]
    for i, (along, across) in enumerate(points):
        xy = table_xy(corner, yaw, along, across)
        r = float(np.hypot(*xy))
        print(f"\n[point {i + 1}/{len(points)}] {along * 1000:.0f} mm along, {across * 1000:.0f} mm across from C = "
              f"base ({xy[0]:.3f}, {xy[1]:.3f}) m, {r * 100:.0f} cm from the base axis"
              + (f"; WARNING: nearer than {NEAR_WARN_M * 100:.0f} cm, joint 4 may reach its limit" if r < NEAR_WARN_M else ""))
        tip = t.touch(f"point {i + 1}/{len(points)}", [xy[0], xy[1], z], z + ABOVE_M)
        if tip is not None:
            da, dc = corner_difference(tip, xy, yaw)
            print(f"[point {i + 1}] fingertip at ({tip[0]:.4f}, {tip[1]:.4f}, {tip[2]:.4f}) m: {da * 1000:+.1f} mm along, "
                  f"{dc * 1000:+.1f} mm across, {(tip[2] - z) * 1000:+.1f} mm above the table top from the point")


def table_axes(yaw):
    """u along the long side, v across into the table (base_link x, y)."""
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([math.sin(yaw), -math.cos(yaw)])


def pose_from_edges(marks, corners):
    """(corner C (x, y), yaw rad) from the points of the long edge at the marks (m from C along it)."""
    c0, c1 = (np.asarray(c, float)[:2] for c in corners[:2])
    d = (c1 - c0) / np.linalg.norm(c1 - c0)
    return c0 - marks[0] * d, math.atan2(d[1], d[0])


def shift_to_plus(corner, yaw, plus, touched_xy):
    """Corner C moved (yaw kept) so the table point `plus` (along, across) lands on `touched_xy`: the edges give the
    yaw, the plus the position (2026-12-09: the edge touches put the edge 18.6 mm off where the plus was)."""
    da, dc = corner_difference(touched_xy, table_xy(corner, yaw, *plus), yaw)
    u, v = table_axes(yaw)
    return np.asarray(corner, float)[:2] + da * u + dc * v, (da, dc)


def final_pose(corner, yaw, z, check, source="touch_check"):
    """(the pose written, where its corner and yaw come from): the touches' when step 4 gave them, else `corner`, `yaw`
    (the board's, or the previous calibration's with --no-board)."""
    if check is not None:
        return {"corner": list(check["corner"]), "yaw_deg": check["yaw_deg"], "z": round(z, 4)}, source
    return ({"corner": [round(float(v), 4) for v in corner], "yaw_deg": round(math.degrees(yaw), 3), "z": round(z, 4)},
            "board")


def record_from_checks(record, record_path, check):
    """The new calibration of --check-only --write: `record`'s (the newest) table, with the corner and yaw of the
    touches `check` (touch_checks' result); its fingertip length and z kept."""
    table = record["config"]["table"]
    pose = {"corner": list(check["corner"]), "yaw_deg": check["yaw_deg"], "z": table["pose"]["z"]}
    return calibration_record(pose, table["size"], {"tip_m": record["measured"]["tip_m"], "corner_from": "touch_check",
                                                    "based_on": record_path, "touch_check": check})


def calibration_record(pose, size, measured):
    """The json written for the day: what the config merges, and the measurement."""
    return {"config": {"table": {"size": [float(v) for v in size], "pose": pose}},
            "measured": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **measured}}


def write_record(kind, record, folder=None):
    """Write calibration/<kind>/<timestamp>.json; returns its path."""
    from gr_blocks_ros import config
    folder = os.path.join(folder or config.calibration_dir(), kind)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, time.strftime("%Y-%m-%d_%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return path


def image_to_gray(msg):
    """sensor_msgs/Image (rgb8, bgr8, mono8) -> grayscale numpy array."""
    import cv2
    data = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    if msg.encoding == "mono8":
        return data[:, :msg.width].copy()
    image = data[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if msg.encoding == "bgr8":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"image encoding {msg.encoding!r}: expected rgb8, bgr8 or mono8")


def jog_problem(tip, step, contact_z, below_m=JOG_BELOW_M):
    """Why the jog `step` from the fingertip at `tip` is refused (it would go more than below_m under the expected
    contact height contact_z), or None."""
    floor = contact_z - below_m
    if tip[2] + step[2] >= floor - 1e-9:
        return None
    room_mm = math.floor(max(0.0, (tip[2] - floor) * 1000) * 10 + 1e-6) / 10
    return (f"refused: the fingertip would be {(contact_z - tip[2] - step[2]) * 1000:.1f} mm below the expected contact "
            f"(limit {below_m * 1000:.0f} mm); from here at most z- {room_mm:.1f}"
            + (" (z- 1 is the smallest step)" if room_mm < 1.0 else ""))


# ================= the arm =================
class Toucher:
    """Moves the closed, downward-pointing gripper to touch points, with your jogging for the last mm."""

    def __init__(self, e):
        self.e = e
        self.arm = e.arm
        self.tip_m = TIP_GUESS_M

    def go(self, tip, roll=0.0, straight=False, collision=True, duration=None):
        """Put the fingertip at `tip` (base_link), pointing down with `roll`. Waits."""
        ee = np.asarray(tip, float) - self.tip_m * DOWN
        if duration is None:
            duration = self.e.TARGET_DURATION if not straight else max(
                self.e.MIN_MOVE_DURATION, np.linalg.norm(ee - self.arm.ee_pose()[0]) / self.e.TRANSIT_SPEED)
        self.arm.move_ik(ee, target=ee + DOWN, pointing=True, roll=roll, straight=straight, collision=collision,
                         duration=duration).wait()

    def joints_text(self):
        """The arm joints in degrees, with the limits of the limited ones (to see why a straight line stops)."""
        limits = {"joint_2": 128.3, "joint_4": 147.3, "joint_6": 119.7}  # kortex_description gen3 7dof, +-deg
        joints = self.arm._joints
        return ", ".join(f"j{i} {math.degrees(joints[f'joint_{i}']):.1f}" + (f" (+-{limits[f'joint_{i}']:.0f})"
                         if f"joint_{i}" in limits else "") for i in range(1, 8) if f"joint_{i}" in joints)

    def tip(self):
        return tip_position(self.arm.ee_pose()[0], self.tip_m)

    def touch(self, label, expected, above_z, below_m=JOG_BELOW_M, roll=0.0, approach_m=CLEARANCE_M):
        """Touch the surface at `expected` (x, y, z base_link) from above; no jog goes more than below_m under it.
        The gripper keeps `roll` throughout; the arm comes down to approach_m above `expected` by itself.
        Returns the fingertip at the touch, or None if skipped. Raises KeyboardInterrupt on q (after going up)."""
        from gr_blocks_ros.experiments.experiment_base import read_line
        from gr_blocks_ros.tools.calibrate import JOG_MAX_MM, JOG_MIN_MM, JOG_MM, parse_jog
        expected = np.asarray(expected, float)
        print(f"\n[{label}] expected contact at ({expected[0]:.3f}, {expected[1]:.3f}, {expected[2]:.3f}) m")
        self.go([expected[0], expected[1], above_z], roll)
        try:  # straight down without asking (approach_m above the expected contact); the jogs then go slowly
            self.go(expected - approach_m * DOWN, roll, straight=True, collision=False)
        except RuntimeError:
            print(f"[{label}] the way down failed at {self.joints_text()}")
            raise
        tip = None
        while True:
            line = read_line(f"x+ x- y+ y- z+ z- [mm, default {JOG_MM:.0f}], touch, s = skip, q = stop> ")
            command = "s" if line is None else line.strip().lower()
            if command == "touch":
                tip = self.tip()
                print(f"[{label}] fingertip at ({tip[0]:.4f}, {tip[1]:.4f}, {tip[2]:.4f}) m")
                break
            if command in ("s", "q"):
                break
            try:
                jog = parse_jog(command)
            except ValueError as error:
                print(error)
                continue
            if jog is None:
                print(f"expected: x+ x- y+ y- z+ z-, optionally with mm ({JOG_MIN_MM:.0f}-{JOG_MAX_MM:.0f}), touch, s or q")
                continue
            step = np.zeros(3)
            step[jog[0]] = jog[1]
            problem = jog_problem(self.tip(), step, expected[2], below_m)
            if problem:
                print(problem)
                continue
            try:
                self.go(self.tip() + step, roll, straight=True, collision=False, duration=self.e.MIN_MOVE_DURATION)
            except RuntimeError as error:
                print(f"jog failed: {error}")
        here = self.tip()
        self.go([here[0], here[1], above_z], roll, straight=True, collision=False)  # straight up
        if command == "q":
            raise KeyboardInterrupt
        return tip


def touch_edges(t, corner, yaw, z):
    """--edges: the fingertips' centre over the long edge at each mark. Returns the "measured" record, or None if
    fewer than 2."""
    u, v = table_axes(yaw)
    roll = roll_for([v[0], v[1], 0.0])  # the closing axis along the edge: the fingertips' 27 mm side across it
    print("\n[edge] jog until, seen along the edge, the table's outer edge cuts the fingertips' 27 mm side in half "
          "(y+ outward), the seam is on the mark (x), a mm above the top; then type touch")
    points, report = [], []
    for i, along in enumerate(EDGE_MARKS):
        mark = table_xy(corner, yaw, along, 0.0)
        tip = t.touch(f"edge {i + 1}/{len(EDGE_MARKS)}: the mark {along * 1000:.0f} mm from C", [mark[0], mark[1], z],
                      z + ABOVE_M, below_m=CAL_BELOW_M, roll=roll)
        if tip is None:
            continue
        da, dc = corner_difference(tip, mark, yaw)
        print(f"[edge {i + 1}] the edge is at ({tip[0]:.4f}, {tip[1]:.4f}) m: {da * 1000:+.1f} mm along, {dc * 1000:+.1f} mm "
              f"across from where the current calibration puts the mark")
        points.append(tip[:2])
        report.append({"mark_m": along, "tip": [round(float(x), 5) for x in tip],
                       "minus_calibration_mm": [round(da * 1000, 1), round(dc * 1000, 1)]})
    if len(points) < 2:
        print("[edge] fewer than 2 touches: no corner and yaw from the edge")
        return None
    c2, yaw2 = pose_from_edges(EDGE_MARKS, points)
    print(f"[edge] the edge gives corner C ({c2[0]:.4f}, {c2[1]:.4f}) m, yaw {math.degrees(yaw2):.2f} deg; the current "
          f"calibration has ({corner[0]:.4f}, {corner[1]:.4f}) m, yaw {math.degrees(yaw):.2f} deg")
    result = {"marks": report, "method": "fingertips' centre over the edge", "edge_corner": [round(float(x), 4) for x in c2],
              "corner": [round(float(x), 4) for x in c2], "yaw_deg": round(math.degrees(yaw2), 3), "plus": None}
    print(f"\n[plus] jog until the fingertips' centre is on the plus ({PLUS_MARK[0] * 1000:.0f} mm along, "
          f"{PLUS_MARK[1] * 1000:.0f} mm across from C), a mm above the top; then type touch (s = keep the edge's C)")
    plus_xy = table_xy(c2, yaw2, *PLUS_MARK)
    tip = t.touch("plus", [plus_xy[0], plus_xy[1], z], z + ABOVE_M, below_m=CAL_BELOW_M)
    if tip is not None:
        c3, (da, dc) = shift_to_plus(c2, yaw2, PLUS_MARK, tip)
        print(f"[plus] the plus is {da * 1000:+.1f} mm along, {dc * 1000:+.1f} mm across from where the edges put it; "
              f"corner C moved to ({c3[0]:.4f}, {c3[1]:.4f}) m (yaw kept from the edges)")
        result["corner"] = [round(float(x), 4) for x in c3]
        result["plus"] = {"mark_m": list(PLUS_MARK), "tip": [round(float(x), 5) for x in tip],
                          "minus_edges_mm": [round(da * 1000, 1), round(dc * 1000, 1)]}
    else:
        print("[plus] skipped: corner C from the edges")
    return result


def touch_checks(t, corner, yaw, z, offset, page_up="along"):
    """Step 4: your fingertip on the two check points. Returns the "measured" record, or None if fewer than 2."""
    points = check_points(offset, page_up)
    print("\n[check] jog until the fingertips' centre is right over the inner checker corner (where two black squares "
          "meet), a mm above the board, then type touch")
    touched, report = [], []
    for i, (along, across) in enumerate(points):
        xy = table_xy(corner, yaw, along, across)
        tip = t.touch(f"check {i + 1}/{len(points)}: the inner corner {along * 1000:.0f} mm along, {across * 1000:.0f} mm "
                      f"across from C", [xy[0], xy[1], z], z + ABOVE_M)
        if tip is None:
            continue
        da, dc = corner_difference(tip, xy, yaw)
        print(f"[check {i + 1}] the touch is {da * 1000:+.1f} mm along, {dc * 1000:+.1f} mm across from the board's "
              f"prediction (x {(tip[0] - xy[0]) * 1000:+.1f}, y {(tip[1] - xy[1]) * 1000:+.1f} mm)")
        touched.append(tip)
        report.append({"along_across_m": [round(along, 4), round(across, 4)], "tip": [round(float(c), 5) for c in tip],
                       "minus_board_mm": [round(da * 1000, 1), round(dc * 1000, 1)]})
    if len(touched) < 2:
        print("[check] fewer than 2 touches: no corner and yaw from the touches")
        return None
    c2, yaw2 = pose_from_touches(points, touched)
    print(f"[check] the touches give corner C ({c2[0]:.4f}, {c2[1]:.4f}) m, yaw {math.degrees(yaw2):.2f} deg; the board "
          f"gave ({corner[0]:.4f}, {corner[1]:.4f}) m, yaw {math.degrees(yaw):.2f} deg")
    return {"points": report, "corner": [round(float(v), 4) for v in c2], "yaw_deg": round(math.degrees(yaw2), 3)}


def camera_pose(arm, frame):
    """T_base_camera from TF (the arm stands still)."""
    import rclpy
    t = arm._tf_buffer.lookup_transform("base_link", frame, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=2.0))
    tr, q = t.transform.translation, t.transform.rotation
    return matrix([tr.x, tr.y, tr.z], [q.x, q.y, q.z, q.w])


def ee_to_camera(arm, frame):
    """The camera's position in end_effector_link (fixed: both are on the last link)."""
    import rclpy
    tr = arm._tf_buffer.lookup_transform("end_effector_link", frame, rclpy.time.Time(),
                                         timeout=rclpy.duration.Duration(seconds=2.0)).transform.translation
    return np.array([tr.x, tr.y, tr.z])


def gaze_tip(camera_xy_z, roll, p_ee_camera, tip_m):
    """The fingertip target for Toucher.go (pointing down with `roll`) that puts the camera over camera_xy_z[:2]
    (camera_xy_z[2] is the fingertip height, as for any Toucher.go)."""
    from gr_blocks_ros.arm.gr_arm import _aim_quaternion
    R = matrix([0, 0, 0], _aim_quaternion(np.zeros(3), DOWN, roll))[:3, :3]
    camera_in_base = R @ p_ee_camera  # from the end effector to the camera, in base_link
    return np.array([camera_xy_z[0] - camera_in_base[0], camera_xy_z[1] - camera_in_base[1], camera_xy_z[2]])


def save_view(gray, K, D, folder=VIEW_DIR):
    """Save what the camera sees over the board (markers and ChArUco corners drawn in, and the board's axes when it
    is found) to folder/board_<time>.png; returns the path (None if it could not be written)."""
    import cv2
    from gr_blocks_ros.tools import charuco_board as cb
    view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    the_board = cb.board()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, the_board.dictionary)
    if ids is not None and len(ids):
        cv2.aruco.drawDetectedMarkers(view, corners, ids)
        cc, ci = cb.detect(gray, the_board)
        if cc is not None:
            cv2.aruco.drawDetectedCornersCharuco(view, cc, ci, (0, 255, 0))
    result = cb.pose(gray, K, D, the_board)
    if result is not None:  # x red (page right), y green (page down), 5 cm
        rvec = cv2.Rodrigues(result[0][:3, :3])[0]
        cv2.drawFrameAxes(view, np.asarray(K, float).reshape(3, 3), np.asarray(D, float), rvec, result[0][:3, 3], 0.05)
    text = f"markers {0 if ids is None else len(ids)}, " + ("board found" if result is not None else "board NOT found")
    cv2.putText(view, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    try:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("board_%Y-%m-%d_%H%M%S.png"))
        cv2.imwrite(path, view)
    except OSError as error:
        print(f"[board] could not save the view: {error}")
        return None
    print(f"[board] the camera's view: {path} ({text})", flush=True)
    return path


def read_board(t, g, offset, page_up="along"):
    """Look down at the board and return (T_base_board, report). Raises RuntimeError if it is not seen well enough."""
    from sensor_msgs.msg import CameraInfo, Image
    from gr_blocks_ros.tools import charuco_board as cb
    arm = t.arm
    yaw = g.table_yaw
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    along, across = board_extent(page_up)
    centre = np.array([*g.table_point(offset[0] + along / 2, offset[1] + across / 2),
                       g.table_z + GAZE_HEIGHT_M])
    roll = roll_for(v if along > across else u)  # the closing axis (the image's width) along the board's longer side
    frames, info = [], []
    arm.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, lambda m: info.append(m), 1)
    arm.create_subscription(Image, CAMERA_TOPIC, lambda m: frames.append(m) if len(frames) < 1 else None, 1)
    deadline = time.monotonic() + 5.0
    while (not frames or not info) and time.monotonic() < deadline:
        time.sleep(0.05)
    if not frames or not info:
        raise RuntimeError(f"no images on {CAMERA_TOPIC} / {CAMERA_INFO_TOPIC}: is kinova_vision running?")
    frame = frames[0].header.frame_id
    # one planned move that puts the camera (not the end effector) over the board's centre: the camera sits at a fixed
    # offset from end_effector_link, turned with the gripper (a straight correction afterwards was often infeasible)
    t.go(gaze_tip(centre, roll, ee_to_camera(arm, frame), t.tip_m), roll)
    print(f"[board] waiting {SETTLE_S:.0f} s for the arm to stop shaking before the images", flush=True)
    time.sleep(SETTLE_S)
    T_base_cam = camera_pose(arm, frame)
    K, D = info[-1].k, info[-1].d
    poses, rms = [], []
    frames.clear()
    saved = []
    for _ in range(FRAMES * 3):
        frames.clear()
        deadline = time.monotonic() + 1.0
        while not frames and time.monotonic() < deadline:
            time.sleep(0.02)
        if not frames:
            continue
        gray = image_to_gray(frames[0])
        if not saved:
            saved.append(save_view(gray, K, D))
        result = cb.pose(gray, K, D)
        if result is not None and result[2] <= MAX_RMS_PX:
            poses.append(T_base_cam @ result[0])
            rms.append(result[2])
        if len(poses) >= FRAMES:
            break
    if len(poses) < MIN_FRAMES:
        raise RuntimeError(f"the board was read in {len(poses)} images (< {MIN_FRAMES}): is it in corner C, lit, in view?")
    T, spread = median_pose(poses)
    return T, {"frames": len(poses), "rms_px": round(float(np.median(rms)), 3), "spread_mm": round(spread * 1000, 2),
               "camera_frame": frame, "intrinsics": [round(float(v), 3) for v in (K[0], K[4], K[2], K[5])]}


def ask_guess(geometry_cls, cfg, size):
    """First day: a rough table pose typed by you."""
    from gr_blocks_ros.experiments.experiment_base import read_line
    print("No table calibration yet: give a rough guess (a tape measure is enough, a few cm off is fine).")
    while True:
        line = read_line("corner C in base_link: x y (m), yaw (deg, 0 = the long side along +x), top z (m, -0.08)> ")
        try:
            x, y, yaw, z = (float(v) for v in (line or "").split())
            break
        except ValueError:
            print("expected 4 numbers, e.g. 0.10 -0.10 0 -0.08")
    cfg = dict(cfg, table=dict(cfg["table"], size=list(size), pose={"corner": [x, y], "yaw_deg": yaw, "z": z}))
    return geometry_cls(cfg)


def main():
    from gr_blocks_ros.tools import charuco_board as cb
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", nargs=2, type=float, default=REAL_TABLE_SIZE, help="the work table: length width (m)")
    parser.add_argument("--page-up", choices=PAGE_UP, default="along",
                        help="how the page lies at C: its top along the long side (bottom-left corner at C) or out of the table")
    parser.add_argument("--board-offset", nargs=2, type=float, default=None,
                        help="from C to the squares' nearest corner: along across (m); default: the page margins")
    parser.add_argument("--no-board", action="store_true", help="only the touches: keep the previous (or guessed) corner and yaw")
    parser.add_argument("--edges", action="store_true",
                        help="no camera: the tip and top touches, then the fingertips' centre over the edge marks EDGE_MARKS")
    parser.add_argument("--check-only", action="store_true",
                        help="only step 4's two checker-corner touches, against the newest table calibration (no camera); "
                             "writes nothing (unless --write)")
    parser.add_argument("--write", action="store_true",
                        help="with --check-only: write a new table calibration with the corner and yaw from the touches")
    parser.add_argument("--touch-at", nargs=2, type=float, action="append", metavar=("ALONG", "ACROSS"),
                        help="only touch this table point (m from C; repeat for more), against the newest calibration")
    parser.add_argument("--plate-mm", type=float, default=PLATE_MM, help="the board's plate thickness (mm), for the check")
    args, rest = parser.parse_known_args()
    if args.check_only and args.no_board:
        parser.error("--check-only and --no-board do not go together")
    if args.write and not args.check_only:
        parser.error("--write goes with --check-only (the full calibration always writes)")
    if args.edges and (args.check_only or args.touch_at or args.no_board):
        parser.error("--edges goes alone (not with --check-only, --touch-at or --no-board)")
    if args.touch_at and (args.check_only or args.no_board):
        parser.error("--touch-at goes alone (not with --check-only or --no-board)")
    for along, across in args.touch_at or []:
        problem = touch_point_problem(along, across, args.size)
        if problem:
            parser.error(problem)
    if args.check_only or args.touch_at:
        record_path, record = newest_table_record()
        tip_m = (record or {}).get("measured", {}).get("tip_m")
        if tip_m is None:
            print("--check-only and --touch-at need a table calibration with a fingertip length: run the full one first")
            return
        pose = record["config"]["table"]["pose"]
        print(f"[calibration] {record_path}: corner C ({pose['corner'][0]:.4f}, {pose['corner'][1]:.4f}) m, yaw "
              f"{pose['yaw_deg']:.2f} deg, top z {pose['z']:.4f} m, fingertip {tip_m * 1000:.1f} mm")
    offset = args.board_offset or default_offset(args.page_up)
    from gr_blocks_ros.experiments import experiment as entry
    cfg, experiment_dir = entry.load(rest)
    if cfg.get("mode") != "real":
        print("table_calibrate is for the real arm (mode real): the sim's table is where the config puts it")
        return
    from gr_blocks_ros.cubes.geometry import Geometry
    g = Geometry(dict(cfg, table=dict(cfg["table"], size=list(args.size))))
    if g.table_corner is None and not (args.check_only or args.touch_at):
        g = ask_guess(Geometry, cfg, args.size)

    import rclpy
    rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    from gr_blocks_ros.experiments.experiment_base import Experiment
    e = Experiment(cfg, make_arm(cfg), experiment_dir)
    # slow planned moves: the experiment squeezes any planned move into 4 s (2.4 s to observe), whatever the joints must
    # turn; across the table that is beyond the real joints' speed: the arm lagged, stopped short and shook (2026-12-02)
    e.TARGET_DURATION = e.OBSERVE_FK_DURATION = PLANNED_MOVE_S
    e.OBSERVE_TIMEOUT = PLANNED_MOVE_S + 10.0
    try:
        e.setup(scene_cubes=False)
        e.arm.move_gripper_dist(0.0, 1.0).wait()  # closed: the fingertips are the probe
    except RuntimeError as error:
        print(f"[start] giving up: {error}")
        return
    t = Toucher(e)
    if not (args.check_only or args.touch_at):  # the tip touch's starting length: the newest measurement, if any
        _, last = newest_table_record()
        t.tip_m = float((last or {}).get("measured", {}).get("tip_m") or TIP_GUESS_M)
        print(f"[tip] starting from a fingertip length of {t.tip_m * 1000:.1f} mm "
              f"({'the newest calibration' if t.tip_m != TIP_GUESS_M else 'the first-day guess'})")
    measured = {}
    try:
        if args.touch_at:
            t.tip_m = tip_m
            touch_points(t, pose, args.touch_at, args.size)
            print("nothing written (--touch-at)")
            return
        if args.check_only:
            t.tip_m = tip_m
            check = touch_checks(t, pose["corner"], math.radians(pose["yaw_deg"]), pose["z"], offset, args.page_up)
            if not args.write:
                print("nothing written (--check-only without --write)")
            elif check is None:
                print("nothing written: --write needs both touches")
            else:
                path = write_record("table", record_from_checks(record, record_path, check))
                print(f"written {path}: corner C ({check['corner'][0]:.4f}, {check['corner'][1]:.4f}) m, yaw "
                      f"{check['yaw_deg']:.2f} deg from the touches, z {pose['z']:.4f} m kept (the config uses it in "
                      "mode real)")
            return
        tip = t.touch("tip: arm table top (z = 0)", [*ARM_TABLE_TOUCH, 0.0], ABOVE_M, below_m=CAL_BELOW_M)
        if tip is None:
            print("the tip touch is needed (it sets the fingertip length); stopping")
            return
        t.tip_m += tip[2]  # the fingertip was at tip[2] with the guess; it is really at z = 0
        measured["tip_m"] = round(t.tip_m, 5)
        print(f"fingertip length: {t.tip_m * 1000:.1f} mm from end_effector_link")

        if args.no_board or args.edges:
            corner, yaw, board_z = np.array(g.table_corner), g.table_yaw, None
            measured["board"] = None  # the corner and yaw were not measured today
            print(f"\n[board] skipped ({'--edges' if args.edges else '--no-board'}): corner C ({corner[0]:.4f}, {corner[1]:.4f}) m and yaw "
                  f"{math.degrees(yaw):.2f} deg kept from the previous calibration or the guess")
        else:
            print("\n[board] reading the board at corner C")
            T_board, report = read_board(t, g, offset, args.page_up)
            corner, yaw, board_z = table_from_board(T_board, offset, args.page_up)
            measured["board"] = report
            print(f"[board] corner C ({corner[0]:.4f}, {corner[1]:.4f}) m, yaw {math.degrees(yaw):.2f} deg "
                  f"({report['frames']} images, {report['rms_px']} px, spread {report['spread_mm']} mm)")
        today = Geometry(dict(cfg, table=dict(cfg["table"], size=list(args.size), pose={
            "corner": corner.tolist(), "yaw_deg": math.degrees(yaw), "z": g.table_z})))

        tops = []
        for i, (along, across) in enumerate(TOP_TOUCHES):
            tip = t.touch(f"top {i + 1}/{len(TOP_TOUCHES)}", [*today.table_point(along, across), g.table_z],
                          g.table_z + ABOVE_M, below_m=TOP_BELOW_M)
            if tip is not None:
                tops.append(tip)
        if not tops:
            print("no top touch: no height; stopping")
            return
        z = float(np.mean([p[2] for p in tops]))
        measured["top"] = [[round(float(c), 5) for c in p] for p in tops]
        check_mm = None if board_z is None else (board_z - (z + args.plate_mm / 1000)) * 1000
        measured["board_minus_touch_mm"] = None if check_mm is None else round(check_mm, 2)
        if args.edges:
            measured["edges"] = touch_edges(t, corner, yaw, z)
        else:
            measured["touch_check"] = touch_checks(t, corner, yaw, z, offset, args.page_up)
    except KeyboardInterrupt:
        print("\nstopped; nothing written")
        return
    except (RuntimeError, ValueError) as error:
        print(f"\nfailed: {error}; nothing written")
        return
    finally:
        try:
            e._go_observe()  # a planned joint move: the straight line back can be infeasible from a touch point
            off = np.linalg.norm(e.arm.ee_pose()[0] - e._observe_pose[0])
            if off > OBSERVE_CHECK_M:  # seen on the fake arm: joint 5 left 180 deg off after a "successful" move
                print(f"WARNING: the arm reported observe but the end effector is {off * 100:.0f} cm from it: check the "
                      f"wrist before any other move ({t.joints_text()})")
        except RuntimeError as error:
            print(f"could not return to observe: {error}")

    if args.edges:
        pose, source = final_pose(corner, yaw, z, measured.get("edges"), "edges")
    else:
        pose, source = final_pose(corner, yaw, z, measured.get("touch_check"))
    if source == "board" and args.no_board:
        source = "previous calibration (--no-board)"
    measured["corner_from"] = source
    print(f"\ntable: corner C ({pose['corner'][0]:.4f}, {pose['corner'][1]:.4f}) m, yaw {pose['yaw_deg']:.2f} deg "
          f"(from the {({'touch_check': 'two check touches', 'edges': 'two edge touches'}).get(source, source)}"
          f"{' and the plus' if source == 'edges' and (measured.get('edges') or {}).get('plus') else ''}), "
          f"top z {pose['z']:.4f} m")
    if check_mm is not None:
        print(f"check: the board's surface is {check_mm:+.1f} mm from the touched top + plate")
    if check_mm is not None and abs(check_mm) > BOARD_CHECK_MM:
        print(f"WARNING: more than {BOARD_CHECK_MM} mm: the wrist camera's intrinsics (or its mounting) are likely off, "
              "so the corner may be off too")
    if len(tops) > 1:
        print(f"top touches spread: {(max(p[2] for p in tops) - min(p[2] for p in tops)) * 1000:.1f} mm")
    path = write_record("table", calibration_record(pose, args.size, measured))
    print(f"written {path} (the config uses it in mode real)")


if __name__ == "__main__":
    main()

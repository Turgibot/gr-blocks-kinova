"""Experiment: a test game for the arm that unstacks and restacks cubes. No real purpose except testing things.

The cube stacks are stored in a 9 x 9 matrix (the db): db[column][row].
  column 0..8, counted from the left (the three towers start at columns 3, 4, 5; 0-2 and 6-8 are free spots).
  row    0..8, counted upwards from the table (row 0 is the cube on the table).
A cell holds the cube there (None = empty).
"""

import json
import os
import select
import sys
import termios
import tty

import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory

from gr_blocks_ros.gr_arm import make_arm

COLUMNS = 9
ROWS = 9

# Where the cubes are, in base_link (m). From worlds/blocks_world_long.sdf: the towers stand at x = 0.85, columns 0.09 m apart
# (column 3 at y = +0.09, 4 at y = 0, 5 at y = -0.09, so column c is at y = 0.09 * (4 - c)): a 4.5 cm gap between columns. The base stands on a
# RAMP_HEIGHT riser, so the table top is z = TABLE_Z (-0.058) in base_link; a cube is 0.045 m high and the cubes of a tower
# are 0.0455 m apart (0.0005 m gap), the first centre FIRST_CUBE_Z = 0.023 above the table top.
RAMP_HEIGHT = 0.058  # m, the riser plate under the robot base (worlds/blocks_world_long.sdf model `ramp`); the real arm's is
                     # "ramp_height" in gr_blocks.json (Experiment ramp_height): TABLE_Z, TABLE_CENTER and RAMP_SIZE are the sim's
TABLE_Z = -RAMP_HEIGHT  # m, the table top in base_link
TOWER_X = 0.85  # was 1.0: at x >= 0.9 columns 0 and 8 (y = +-0.48) are out of reach at rows 0-1 (IK, 15 deg approach)
COLUMN_SPACING = 0.09  # m, cube 0.045 + gap 0.045
FIRST_CUBE_Z = 0.023  # m, above the table top
ROW_SPACING = 0.0455
CUBE_SIZE = 0.045
TCP_OFFSET = 0.177  # m, from end_effector_link along its approach axis to the finger pads (URDF)

# The three towers at the start, bottom to top, by column (worlds/blocks_world_long.sdf); each letter is the model block_<letter>.
TOWERS = ((3, "RETH"), (4, "OMSL"), (5, "ABWF"))

OPEN_MM = 70.0  # gripper opening (contact-surface gap) while going to a target
TARGET_DURATION = 4.0  # s, the arm's move from observe to a target
GRIPPER_OPEN_FRACTION = 0.4  # the gripper opens within this fraction of TARGET_DURATION (it must finish before 50 %)
TRANSIT_CLEARANCE = 0.05  # m, the held cube (and fingers) keep at least this distance from every cube on the way
FINGER_MARGIN_Y = 0.02  # m, estimate: how far the closed fingers stick out past the held cube's sides (y), counted in the clearance
DESCENT_SLOPE = 1.0  # dz/dy of the sideways descent after the tallest column (1.0 = 45 deg)
TRANSIT_SPEED = 0.10  # m/s, lift, sideways move and descent (straight lines)
OBSERVE_SPEED = 1.25 * TRANSIT_SPEED  # m/s, the straight-line return to observe (25 % faster)
OBSERVE_FK_DURATION = 2.4  # s, the joint move to observe at start (was 3.0; 25 % faster)
START_ATTEMPTS = 3  # tries per start-up step before the experiment gives up
OBSERVE_TIMEOUT = 8.0  # s, the move to observe at start (2.4 s move + ~1 s planning); the first action goal after start-up
                       # sometimes gets no answer, and the retry then succeeds: a short limit keeps that wait short
GRIPPER_START_TIMEOUT = 8.0  # s, each gripper step of the start-up (closing, then opening): ~4.7 s for a full stroke at the slowest speed
MIN_MOVE_DURATION = 1.0  # s, shortest straight move
PLACE_CLEARANCE = 0.02  # m, the held cube arrives this far above its place and is then lowered onto the stack
PLACE_LOWER_DURATION = 1.0  # s
RETREAT_M = 0.10  # m, after releasing: straight back along -x, then to observe
RETREAT_DURATION = 1.5  # s

# A move whose pick or place is on the table (row 0) reaches with the approach axis tilted DIAGONAL_PITCH down from +x, for the
# whole move (pick and place): the cube is welded to the gripper, so it must be put down at the same tilt it was picked at,
# or it lands rotated. A horizontal grasp at row 0 puts end_effector_link 2.3 cm above the table and the links hit it.
# 15 deg, not 45: at 45 deg the end effector sits ~5 cm further out and most cells are out of reach (no IK); at 15 deg every
# cell is reachable with the table in the scene (lowest pad corner ~8 mm above the table at row 0).
DIAGONAL_PITCH = np.radians(15.0)
# Rows up to TILT_MAX_ROW get the tilted approach. Row 1 too: a level grasp there (end effector 7 cm above the table) has no IK
# solution in the arm's usual configuration, so MoveIt answers with another one 3-4.6 rad away and the arm swings ("4 3" after
# "4 5", "4 5"); tilted, the same moves stay within 0.56 rad.
TILT_MAX_ROW = 1
# A tilted grasp holds the cube this far above its centre (z): at the cube width (45 mm, the real fingers stop on the cube) the
# pads' lower corners reach below the cube's bottom and, at row 0, 0.5 mm into the table as the cube is set down ("3 0").
# The aim (and the straight lines) then go through this raised point instead of the cube centre: the gripper keeps its pitch.
TILT_GRASP_RAISE = 0.006  # m

# The table and the riser for MoveIt (worlds/blocks_world_long.sdf: table centre (0.5, 0, 0.15) in the world, 1.5 x 1.0 x 0.3 m;
# base_link is at world z = 0.30 + RAMP_HEIGHT, so the table top is z = TABLE_Z in base_link). The riser (RAMP_SIZE, centred
# under the base) carries the base: the base_link mesh bottom is exactly at z = 0, so the MoveIt riser box is TABLE_GAP lower,
# or the robot would start in collision. With them, IK, joint plans and straight lines all avoid the table and the riser.
TABLE_CENTER = (0.5, 0.0, TABLE_Z - 0.15)
TABLE_SIZE = (1.5, 1.0, 0.3)
TABLE_GAP = 0.002  # m
RAMP_SIZE = (0.20, 0.20, RAMP_HEIGHT)  # m, assumed footprint (the real riser's size is not recorded)

# Score: each pick and place is one move. A word built in its minimal number of moves (from the starting towers) scores
# MAX_SCORE; every move beyond the minimum takes one point off, down to 0:  score = max(0, MAX_SCORE - max(0, moves - minimum)).
MAX_SCORE = 10


def load_vocabulary():
    """The words of the paper (the goals in data/blockworld.json), e.g. HER, MOTHER, MASTER, each with its minimal number of
    pick-and-place moves from the starting towers: {word: minimum}. The paper's cost_one_agent counts the classical actions
    (pick-up/unstack + put-down/stack), two per pick and place, so minimum = cost_one_agent / 2 (HER: 6 -> 3). Checked against
    an A* search over the board for all 12 words."""
    with open(os.path.join(get_package_share_directory("gr_blocks_ros"), "data", "blockworld.json")) as f:
        return {word: cost["cost_one_agent"] // 2 for word, cost in json.load(f)["goals"].items()}


def score(moves, minimum):
    """MAX_SCORE for a word built in `minimum` moves, one point less per extra move, never below 0."""
    return max(0, MAX_SCORE - max(0, moves - minimum))


def read_line(prompt):
    """Read a line from the terminal; returns None when Esc is pressed (arrow keys and other escape sequences are ignored)."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    if not sys.stdin.isatty():  # piped input: no keys, just lines (None at the end of the input)
        line = sys.stdin.readline()
        return line.rstrip("\n") if line else None
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # keys arrive one by one; Ctrl+C still works
        text = ""
        while True:
            ch = os.read(fd, 1).decode(errors="ignore")
            if ch == "\x1b":
                if select.select([fd], [], [], 0.05)[0]:  # more bytes follow: an arrow key etc., not Esc; drop it
                    while select.select([fd], [], [], 0.01)[0]:
                        os.read(fd, 1)
                    continue
                print()
                return None
            if ch in ("\r", "\n"):
                print()
                return text
            if ch in ("\x7f", "\b"):
                if text:
                    text = text[:-1]
                    sys.stdout.write("\b \b")
            elif ch.isprintable() and ch:
                text += ch
                sys.stdout.write(ch)
            sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def load_config():
    """config/gr_blocks.json (installed copy), the same file the launch reads."""
    with open(os.path.join(get_package_share_directory("gr_blocks_ros"), "config", "gr_blocks.json")) as f:
        return json.load(f)


class Experiment:
    def __init__(self, arm, towers=TOWERS, free_play=False, ramp_height=RAMP_HEIGHT, columns=COLUMNS,
                 table_size=TABLE_SIZE[:2], table_center=TABLE_CENTER[:2], columns_y=0.0):
        """arm: the GrArm that plays (make_arm builds the one for the mode in gr_blocks.json).
        towers: the starting towers, ((column, letters bottom to top), ...); the sim's must be TOWERS (its world's cubes).
        free_play: no word and no score, only the moves the user types (e.g. the real arm with a few cubes).
        ramp_height: m, the riser under the base: the table top is that far below base_link (cube heights, MoveIt boxes).
        columns: how many columns, COLUMN_SPACING apart and centred on y = columns_y (m, base_link; 0 = straight ahead).
        table_size, table_center: (x, y) of the table top in base_link (m), for the MoveIt table box."""
        self._columns = columns
        self._table_size = (table_size[0], table_size[1], TABLE_SIZE[2])
        self._table_center_xy = tuple(table_center)
        self._towers = towers
        self._free_play = free_play
        self._ramp_height = ramp_height
        self._table_z = -ramp_height  # the table top in base_link (TABLE_Z in the sim)
        self._db = None  # db[column][row], see _reset_board
        self._reset_board()
        # positions[column][row] = (x, y, z) of the centre of a cube at that cell, in base_link (not joint angles)
        # column c at y = columns_y + COLUMN_SPACING * ((columns - 1) / 2 - c): 9 columns -> 4 - c (the sim's), 7 -> 3 - c
        self._positions = [[(TOWER_X, columns_y + COLUMN_SPACING * ((columns - 1) / 2 - column), self._table_z + FIRST_CUBE_Z + ROW_SPACING * row)
                            for row in range(ROWS)] for column in range(columns)]
        self._observe_pose = None  # (position, quaternion) of end_effector_link at observe, recorded in start()
        self._vocabulary = load_vocabulary()
        self._word = None  # chosen in start()
        self._moves = 0  # pick and places done since the word was chosen
        self._arm = arm

    def _add_table(self):
        """Put the table and the riser under the base into MoveIt's planning scene as collision boxes (see TABLE_CENTER),
        so no move goes through them."""
        table_center = (*self._table_center_xy, self._table_z - self._table_size[2] / 2)
        ramp_size = (RAMP_SIZE[0], RAMP_SIZE[1], self._ramp_height)
        self._arm.add_collision_boxes([("table", self._table_size, table_center),
                                       ("ramp", ramp_size, (0.0, 0.0, -self._ramp_height / 2 - TABLE_GAP))])

    def _go_observe(self):
        """Every move starts and ends here: the arm at the `observe` pose (config/poses.json), the gripper open to OPEN_MM.

        One step after the other: close the gripper, move the arm, then open the gripper. The real arm may start folded
        (Kinova's Retract pose), where open fingers reach into the arm's lower links: MoveIt then refuses to plan (start
        state in collision), and they may touch the real arm. Closed, the fingers are clear of it.
        """
        with open(os.path.join(get_package_share_directory("gr_blocks_ros"), "config", "poses.json")) as f:
            observe = json.load(f)["observe"]
        steps = (("closing the gripper", lambda: self._arm.move_gripper_dist(0.0, 1.0), GRIPPER_START_TIMEOUT),
                 ("the arm's move to observe", lambda: self._arm.move_fk(observe, OBSERVE_FK_DURATION), OBSERVE_TIMEOUT),
                 ("opening the gripper", lambda: self._arm.move_gripper_dist(OPEN_MM, 1.0), GRIPPER_START_TIMEOUT))
        for name, start, timeout in steps:
            handle = start()
            if not handle.wait(timeout):  # False = timed out (raises if the move failed)
                handle.cancel()
                raise TimeoutError(f"{name} did not finish within {timeout:.0f} s")

    def _reset_board(self):
        """The db as the starting towers (TOWERS: those of worlds/blocks_world_long.sdf), bottom to top. Columns count from the
        left as the robot sees the table (the robot faces +x, so its left is +y): column 3 is the tower at y = +0.09, 4 at
        y = 0, 5 at y = -0.09."""
        self._db = [[None] * ROWS for _ in range(self._columns)]
        for column, tower in self._towers:
            for row, letter in enumerate(tower):
                self._db[column][row] = letter

    def _with_retry(self, label, step):
        """Run start-up step `step()` up to START_ATTEMPTS times, printing progress; returns its result.

        Every step has its own time limit (OBSERVE_TIMEOUT for the move, ~10 s for MoveIt's answer, 5 s for TF), so none hangs."""
        for attempt in range(1, START_ATTEMPTS + 1):
            print(f"[start] {label} (attempt {attempt}/{START_ATTEMPTS}) ...", flush=True)
            try:
                result = step()
                print(f"[start] {label}: ok", flush=True)
                return result
            except (RuntimeError, TimeoutError) as error:
                print(f"[start] {label}: failed: {error}", flush=True)
        raise RuntimeError(f"{label} failed {START_ATTEMPTS} times. Is gr_blocks.launch.py running (with MoveIt) "
                           "in this terminal's ROS_DOMAIN_ID (and GZ_PARTITION in the sim)?")

    def _reset_cubes(self):
        """Put every cube back in its starting tower (the arm's reset_cubes: a teleport in the sim), whether or not it was moved."""
        self._arm.reset_cubes([(letter, self._positions[column][row])
                               for column, tower in self._towers for row, letter in enumerate(tower)])

    def start(self):
        """Start-up, each step with a time limit and START_ATTEMPTS tries (raises RuntimeError if one keeps failing): the
        table and riser into MoveIt, the arm to `observe` with the gripper open, its end-effector pose recorded. Then ask the
        user for a word from the paper vocabulary (the goal), or `r` to put the cubes back in their starting towers (the
        board too) and ask again. The cubes are not reset otherwise: the board assumes the starting towers.
        Returns the word, or None if the user pressed Esc."""
        print("[start] starting the experiment: gr_blocks.launch.py must be running", flush=True)
        self._with_retry("adding the table and the riser to MoveIt", self._add_table)
        self._with_retry("moving the arm to observe", self._go_observe)
        # where _return_to_observe goes back to, in a straight line
        self._observe_pose = self._with_retry("recording the observe pose", self._arm.ee_pose)
        print("[start] ready", flush=True)
        while True:
            if self._free_play:
                print("Free play: no word, no score. r to reset the cubes to the starting towers, Enter to start")
                line = read_line("r / Enter (Esc to exit)> ")
            else:
                print("Pick a word (minimal moves):", ", ".join(f"{w} ({n})" for w, n in self._vocabulary.items()))
                print("or r to reset the cubes to the starting towers")
                line = read_line("word / r (Esc to exit)> ")
            if line is None:
                return None
            word = line.strip().upper()
            if self._free_play and word == "":
                self._moves = 0
                return ""
            if word == "R":
                self._with_retry("resetting the cubes", self._reset_cubes)
                self._reset_board()
                self.show_board()
                continue
            if word in self._vocabulary:
                self._word = word
                self._moves = 0
                print(f"{word}: minimum {self._vocabulary[word]} moves for {MAX_SCORE} points, one point less per extra move")
                return word
            print(f"{word!r} is not in the vocabulary")

    def show_board(self):
        """Print the db: row 0 (the table) at the bottom, columns 0..8 from the left."""
        for row in range(ROWS - 1, -1, -1):
            print(f"{row} | " + " ".join(self._db[column][row] or "." for column in range(self._columns)))
        print("    " + "-" * (2 * self._columns - 1))
        print("    " + " ".join(str(column) for column in range(self._columns)))

    def ask_move(self):
        """Ask the user for a move as "SRC DEST" columns (e.g. "3 0"); returns (src_column, dest_column), or None on Esc."""
        while True:
            line = read_line("move (SRC_COLUMN DEST_COLUMN, Esc to exit)> ")
            if line is None:
                return None
            parts = line.split()
            try:
                src, dest = int(parts[0]), int(parts[1])
                if len(parts) == 2 and 0 <= src < self._columns and 0 <= dest < self._columns:
                    return src, dest
            except (IndexError, ValueError):
                pass
            print(f"expected: two columns 0-{self._columns - 1}, e.g. 3 0")

    def is_done(self):
        """True when the word is created in one of the columns.

        As in the paper (goal = "X on Y" pairs, last letter on the table), a column spells the word when, from the table
        upwards, it holds the word's letters last to first: the last letter on the table, the first letter on top of the
        stack. (HER: R on the table, E on R, H on E.)
        """
        if self._free_play:
            return False
        letters = list(reversed(self._word))
        return any(self._db[column][: len(letters)] == letters for column in range(self._columns))

    def _height(self, column):
        """Number of cubes in a column."""
        return sum(cube is not None for cube in self._db[column])

    @staticmethod
    def _approach(diagonal):
        """Unit approach direction (the gripper's +z) in base_link: +x (horizontal), or +x tilted DIAGONAL_PITCH down.

        Both lie in the x-z plane, so the closing axis stays horizontal along y: the pads are parallel to the cube's side faces.
        """
        if not diagonal:
            return np.array([1.0, 0.0, 0.0])
        return np.array([np.cos(DIAGONAL_PITCH), 0.0, -np.sin(DIAGONAL_PITCH)])

    @staticmethod
    def _grip_offset(approach):
        """Where the grasp holds the cube, relative to its centre: TILT_GRASP_RAISE up for a tilted approach, else the centre."""
        return np.array([0.0, 0.0, TILT_GRASP_RAISE if approach[2] != 0 else 0.0])

    @staticmethod
    def _grasp_position(cube, approach):
        """End effector position that puts the pad frame where the approach line through the grip point (the cube centre,
        raised by _grip_offset when tilted) enters the cube.

        Horizontal: the front face, CUBE_SIZE / 2 before the centre. Tilted by p <= 45 deg: still the front face,
        CUBE_SIZE / 2 / cos(p) before the grip point (at 45 deg and no raise, the top-front edge).
        """
        depth = (CUBE_SIZE / 2) / max(abs(approach[0]), abs(approach[2]))
        return np.asarray(cube, float) + Experiment._grip_offset(approach) - approach * (depth + TCP_OFFSET)

    def _reach(self, cube, approach):
        """From observe: open the gripper and point at `cube` (x, y, z, the centre of a cube cell) along `approach`, reaching
        it with the pad frame where the approach line enters the cube (see _grasp_position). Returns the end effector position.

        The gripper opens to OPEN_MM within GRIPPER_OPEN_FRACTION of the arm's move, which starts at the same time. The
        first part of the way lines the gripper up on the approach line behind the cube (for a diagonal approach: higher
        and further back); the last part is a straight line along `approach` to it (GrArm align).
        """
        cube = np.asarray(cube, float)
        position = self._grasp_position(cube, approach)
        gripper = self._arm.move_gripper_dist(OPEN_MM, GRIPPER_OPEN_FRACTION * TARGET_DURATION)
        arm = self._arm.move_ik(position, target=cube + self._grip_offset(approach), pointing=True, align=True,
                                duration=TARGET_DURATION)
        arm.wait()
        gripper.wait()
        return position

    def _top_z(self, column, skip_top=False):
        """z of the top of `column`'s stack (TABLE_Z when it is empty); skip_top: without its top cube (the one held)."""
        height = self._height(column) - (1 if skip_top else 0)
        if height <= 0:
            return self._table_z
        return self._table_z + FIRST_CUBE_Z + CUBE_SIZE / 2 + ROW_SPACING * (height - 1)

    @staticmethod
    def _transit_profile(y_src, y_dest, columns):
        """Sideways path of the held cube's centre as (y, z) corners, from above the source to above the destination.

        columns: (y, z_required) of each column the cube passes, where z_required is the lowest cube-centre z that keeps it
        TRANSIT_CLEARANCE above that column's top. A column counts while the held cube + fingers (half-width
        CUBE_SIZE / 2 + FINGER_MARGIN_Y) are within TRANSIT_CLEARANCE of its footprint (half-width CUBE_SIZE / 2) in y.
        The path starts at the highest requirement (the lift), never climbs (it follows the highest requirement still ahead),
        and descends at DESCENT_SLOPE once the requirement ahead allows it: so it only comes down after the tallest column
        is passed (with several equally tall columns, the last of them in the direction of travel, even across lower columns
        in between), and every cube keeps at least TRANSIT_CLEARANCE vertically or horizontally.
        """
        reach = CUBE_SIZE / 2 + FINGER_MARGIN_Y + CUBE_SIZE / 2 + TRANSIT_CLEARANCE  # |y - y_column| below which a column counts
        length = abs(y_dest - y_src)
        sign = 1.0 if y_dest >= y_src else -1.0
        s = np.linspace(0.0, length, max(2, int(round(length / 0.001)) + 1))  # 1 mm samples along the way
        y = y_src + sign * s
        need = np.full(s.shape, -np.inf)
        for y_column, z_column in columns:
            need = np.where(np.abs(y - y_column) < reach, np.maximum(need, z_column), need)
        ahead = np.maximum.accumulate(need[::-1])[::-1]  # highest requirement from here to the destination: never climb
        z = ahead.copy()
        for i in range(1, len(s)):  # descend no steeper than DESCENT_SLOPE
            z[i] = max(ahead[i], z[i - 1] - DESCENT_SLOPE * (s[i] - s[i - 1]))
        corners = [0]  # the samples where the slope changes
        for i in range(1, len(s) - 1):
            if abs((z[i + 1] - z[i]) - (z[i] - z[i - 1])) > 1e-6:
                corners.append(i)
        corners.append(len(s) - 1)
        # merge corners (the 1 mm sampling leaves 1 mm kinks): from each kept corner go straight to the furthest corner whose
        # straight line stays above the requirement and within 3 mm of the path; each remaining corner is one straight move
        kept = [0]
        while kept[-1] != len(s) - 1:
            start = kept[-1]
            best = next(c for c in corners if c > start)
            for c in corners:
                if c <= best:
                    continue
                line = z[start] + (z[c] - z[start]) * (s[start:c + 1] - s[start]) / (s[c] - s[start])
                if np.all(line >= ahead[start:c + 1] - 1e-9) and np.all(line <= z[start:c + 1] + 0.003):
                    best = c
            kept.append(best)
        return [(float(y[i]), float(z[i])) for i in kept]


    def _return_to_observe(self):
        """Back to observe after a place: a straight line of the end effector to its pose at observe (recorded in start()),
        not a joint move, so the gripper does not sweep through the stacks (MoveIt does not know the cubes, only the table).
        The camera is on the last link, so the same end-effector pose gives the same view even if the joints differ a little."""
        position, orientation = self._observe_pose
        distance = np.linalg.norm(position - self._arm.ee_pose()[0])
        arm = self._arm.move_ik(position, orientation=orientation, pointing=False, straight=True,
                                duration=max(MIN_MOVE_DURATION, distance / OBSERVE_SPEED))
        gripper = self._arm.move_gripper_dist(OPEN_MM, 1.0)
        arm.wait()
        gripper.wait()

    def _straight(self, position, target, duration=None):
        """Straight line of the end effector to `position`, aiming at `target` (the aim keeps the orientation of the grasp);
        timed at TRANSIT_SPEED unless `duration` is given. Waits for it."""
        if duration is None:
            distance = np.linalg.norm(np.asarray(position) - self._arm.ee_pose()[0])
            duration = max(MIN_MOVE_DURATION, distance / TRANSIT_SPEED)
        self._arm.move_ik(position, target=target, pointing=True, straight=True, duration=duration).wait()

    def play(self, src_column, dest_column):
        """Test move: the arm reaches the top cube of `src_column` with the gripper open, grasps it (arm.grasp),
        lifts it straight up until its bottom is TRANSIT_CLEARANCE above the tallest column between source and destination,
        moves sideways (along y, same orientation) above the destination, coming down at DESCENT_SLOPE once the tallest column
        is passed but always TRANSIT_CLEARANCE from every cube (_transit_profile), lowers it straight down onto the stack in
        `dest_column` (on the table if empty), releases the cube and opens the gripper (arm.release), updates the db, backs up 10 cm along the
        approach and goes back to observe in a straight end-effector line (_return_to_observe, not a joint move).

        The approach is horizontal (+x), or diagonal (DIAGONAL_PITCH down) for the whole move when the pick or the place is on
        the table or just above it (row <= TILT_MAX_ROW): the reach and the place then come down a diagonal from higher up, so
        the links stay off the table.

        The gripper opens on the way to the cube (see _reach) and stays open (OPEN_MM): the move ends at observe with the arm
        and gripper as every move starts. If the move fails, a cube that is held is released and the arm goes back to observe before the error is raised.
        """
        if not self._db[src_column][0]:
            raise ValueError(f"column {src_column} is empty: nothing to pick")
        place_row = self._height(dest_column) - (1 if dest_column == src_column else 0)  # the picked cube is gone from its column
        if place_row >= ROWS:
            raise ValueError(f"column {dest_column} is full")
        try:
            pick_row = self._height(src_column) - 1
            letter = self._db[src_column][pick_row]
            cube = np.array(self._positions[src_column][self._height(src_column) - 1])
            approach = self._approach(diagonal=min(pick_row, place_row) <= TILT_MAX_ROW)
            position = self._reach(cube, approach)
            self._arm.grasp(letter)  # close on the cube: it now keeps its place relative to the gripper
            # the destination: the held cube goes where the cell centre `dest` is, so the end effector is where it was relative to the
            # cube at the pick (same approach, same _grasp_position). Every move below keeps the grasp's aim (orientation).
            dest = np.array(self._positions[dest_column][place_row])
            ee = self._grasp_position(dest, approach)
            # the sideways path of the held cube's centre: lift straight up over the source, then sideways (y), coming down after
            # the tallest column while keeping TRANSIT_CLEARANCE from every cube (see _transit_profile); one straight move per segment
            # the columns from source to destination, plus the one just outside each end: with COLUMN_SPACING (0.09) below the
            # clearance reach (0.115, see _transit_profile) those neighbours are also within 5 cm of the path near its ends
            low, high = sorted((src_column, dest_column))
            columns = [(self._positions[c][0][1], self._top_z(c, skip_top=c == src_column) + TRANSIT_CLEARANCE + CUBE_SIZE / 2)
                       for c in range(max(0, low - 1), min(self._columns - 1, high + 1) + 1)]
            grip = position - cube  # end effector relative to the held cube's centre: constant while it is held
            aim = self._grip_offset(approach)  # the aim goes through the grip point, so the gripper keeps the grasp's pitch
            for y, z in self._transit_profile(cube[1], dest[1], columns):
                point = np.array([cube[0], y, z])
                self._straight(point + grip, point + aim)  # the first corner is straight above the source: the lift
            above = np.array([0.0, 0.0, PLACE_CLEARANCE])  # straight down to just above the place, then set it down slowly
            self._straight(ee + above, dest + above + aim)
            self._straight(ee, dest + aim, duration=PLACE_LOWER_DURATION)  # lower it onto the stack (or the table)
            self._arm.release(letter, OPEN_MM, GRIPPER_OPEN_FRACTION * TARGET_DURATION)  # the cube stays on the stack, the gripper opens
            self._db[src_column][pick_row] = None  # the cube is now on top of the destination stack
            self._db[dest_column][place_row] = letter
            self._moves += 1  # a pick and place is done once the cube is on its new place
            retreat = -RETREAT_M * approach  # back out the way the gripper came in (up the diagonal, or along -x) before observe
            self._arm.move_ik(ee + retreat, target=dest + retreat + aim, pointing=True, straight=True, duration=RETREAT_DURATION).wait()
            self._return_to_observe()
        except RuntimeError:
            try:
                self._arm.recover()  # e.g. a protective stop on the real arm (nothing to do in the sim)
            except RuntimeError as error:
                print(f"could not clear the robot's fault: {error}")
            try:
                if self._arm.held:  # a failed move must not leave a cube held: it would block every later move
                    self._arm.release(self._arm.held, OPEN_MM, GRIPPER_OPEN_FRACTION * TARGET_DURATION)
            except RuntimeError as error:
                print(f"could not release the cube: {error}")
            try:
                self._return_to_observe()
            except RuntimeError as error:
                print(f"could not return to observe: {error}")
            raise


def make_experiment(cfg):
    """The Experiment for gr_blocks.json `cfg`: in real mode with its "towers", "free_play", "ramp_height", "columns",
    "columns_y", "table_size" and "table_center"; the sim's are its world's (TOWERS, RAMP_HEIGHT, COLUMNS, TABLE_SIZE, TABLE_CENTER)."""
    if cfg.get("mode") == "real":
        towers = tuple((int(column), letters) for column, letters in cfg.get("towers", {}).items()) or TOWERS
        return Experiment(make_arm(cfg), towers, cfg.get("free_play", False), cfg.get("ramp_height", RAMP_HEIGHT),
                          cfg.get("columns", COLUMNS), cfg.get("table_size", TABLE_SIZE[:2]),
                          cfg.get("table_center", TABLE_CENTER[:2]), cfg.get("columns_y", 0.0))
    return Experiment(make_arm(cfg))


def main():
    """python3 -m gr_blocks_ros.experiment   (the sim must be running, see docs/HANDOFF_SESSION4.md)"""
    rclpy.init()
    experiment = make_experiment(load_config())
    try:
        if experiment.start() is None:  # Esc
            return
    except RuntimeError as error:
        print(f"[start] giving up: {error}")
        return
    while True:
        experiment.show_board()
        move = experiment.ask_move()
        if move is None:  # Esc
            break
        try:
            experiment.play(*move)
        except (RuntimeError, ValueError) as error:  # e.g. no IK solution (out of reach), empty source column
            print(f"move failed: {error}")
        if experiment._free_play:
            print(f"moves: {experiment._moves}")
            continue
        minimum = experiment._vocabulary[experiment._word]
        print(f"moves: {experiment._moves} (minimum {minimum})")
        if experiment.is_done():  # the word is created in one of the columns
            experiment.show_board()
            print(f"{experiment._word} is built in {experiment._moves} moves (minimum {minimum}). "
                  f"Score: {score(experiment._moves, minimum)} / {MAX_SCORE}. Game over.")
            break


if __name__ == "__main__":
    main()

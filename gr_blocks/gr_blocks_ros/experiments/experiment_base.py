"""Experiment: the base class of every experiment. A sub-experiment lives in its own folder (experiments/<name>/) with an
experiment.py that subclasses it and an experiment.json with the config values it changes (gr_blocks_ros.config); it
overrides the hooks it needs and inherits the rest. Without an experiment.py the folder runs this class as it is.

What the base class does:
  setup()            the table and the ramp into MoveIt, the arm to `observe` (gripper open), its pose recorded, the cubes
                     into MoveIt (moveit_cubes)
  reset()            the cubes back to their starting poses (a teleport in the sim, by hand on the real arm)
  pick_and_place(m)  one Move: reach the cube along its face, grasp, lift, carry clear of every other cube, set it down,
                     release, back to observe
  play(src, dest)    the same between grid columns (the top cube of src onto the stack of dest)
  run()              setup, choose_goal, then next_move / pick_and_place / on_move until is_done or Esc

Hooks (override in a subclass):
  observe_cubes()    {id: (x, y, z, yaw)} of the cubes now; default: where the experiment put them (no sensing). A vision
                     experiment returns the measured poses; refresh() then updates the board and MoveIt's scene
  choose_goal()      before the first move; None = exit. Default: free play (Enter to start, r to reset)
  next_move()        the next Move (or (src, dest) columns), None = exit. Default: ask the user
  is_done()          True ends the run. Default: never
  on_move(move)      after each move (also a failed one: self.last_error is its error, else None). Default: print the
                     number of moves
  on_finish()        when is_done() turned True
The motion constants below are class attributes: a subclass changes one by redefining it (e.g. OPEN_MM for other cubes).

Cubes and poses: board.Board (poses (x, y, z, yaw) in base_link, stacks, on / ontable / clear); geometry.Geometry (table,
ramp, cube size, grid); cube.Cube (ids, faces). The board's grid view is the old db: grid[column][row].
"""
import math
import os
import select
import sys
import termios
import tty
from dataclasses import dataclass

import numpy as np

from gr_blocks_ros.cubes.board import Board, start_poses
from gr_blocks_ros.cubes.cube import cubes as config_cubes
from gr_blocks_ros.cubes.geometry import Geometry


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


@dataclass
class Move:
    """Move cube `cube` onto one target: on top of cube `on`, on top of grid column `column` (on the table if it is
    empty), or on the table at `xy` (base_link). yaw: the cube's yaw at the place (rad); None = as the hand carries it
    (the yaw it had)."""
    cube: str
    on: str | None = None
    column: int | None = None
    xy: tuple | None = None
    yaw: float | None = None

    def __str__(self):
        where = (f"on {self.on}" if self.on is not None else f"to column {self.column}" if self.column is not None
                 else f"at x {self.xy[0]:.3f} y {self.xy[1]:.3f}")
        return f"{self.cube} {where}" + (f" yaw {math.degrees(self.yaw):.0f} deg" if self.yaw is not None else "")


def fold_yaw(yaw):
    """The yaw of the cube face nearest to facing the robot (+x approach): yaw folded into [-45, 45) deg."""
    return (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4


def wrap(angle):
    """angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Experiment:
    # ---- motion constants (a subclass may redefine any of them) ----
    TCP_OFFSET = 0.177  # m, from end_effector_link along its approach axis to the finger pads (URDF)
    OPEN_MM = 70.0  # gripper opening (contact-surface gap) while going to a target
    TARGET_DURATION = 4.0  # s, the arm's move from observe to a target
    GRIPPER_OPEN_FRACTION = 0.4  # the gripper opens within this fraction of TARGET_DURATION (it must finish before 50 %)
    TRANSIT_CLEARANCE = 0.05  # m, the held cube (and fingers) keep at least this distance from every cube on the way
    FINGER_MARGIN_Y = 0.02  # m, estimate: how far the closed fingers stick out past the held cube's sides, counted in the clearance
    DESCENT_SLOPE = 1.0  # dz/ds of the sideways descent after the tallest stack (1.0 = 45 deg)
    TRANSIT_SPEED = 0.10  # m/s, lift, sideways move and descent (straight lines)
    OBSERVE_SPEED = 1.25 * TRANSIT_SPEED  # m/s, the straight-line return to observe (25 % faster)
    OBSERVE_FK_DURATION = 2.4  # s, the joint move to observe at start
    START_ATTEMPTS = 3  # tries per start-up step before the experiment gives up
    OBSERVE_TIMEOUT = 8.0  # s, the move to observe at start (2.4 s move + ~1 s planning); the first action goal after start-up
                           # sometimes gets no answer, and the retry then succeeds: a short limit keeps that wait short
    GRIPPER_START_TIMEOUT = 8.0  # s, each gripper step of the start-up: ~4.7 s for a full stroke at the slowest speed
    MIN_MOVE_DURATION = 1.0  # s, shortest straight move
    PLACE_CLEARANCE = 0.02  # m, the held cube arrives this far above its place and is then lowered onto the stack
    PLACE_LOWER_DURATION = 1.0  # s
    RETREAT_M = 0.10  # m, after releasing: straight back along the approach, then to observe
    RETREAT_DURATION = 1.5  # s
    # A move whose pick or place is low (centre at most TILT_MAX_Z high in base_link) reaches with the approach axis tilted
    # DIAGONAL_PITCH down, for the whole move: the cube is held rigidly, so it must be put down at the tilt it was picked
    # at. A level grasp that low has no IK solution in the arm's usual configuration (MoveIt answers with one 3-4.6 rad
    # away and the arm swings), and the links would hit the table. 15 deg: at 45 most cells are out of reach. With the
    # 80 mm riser rows 0-2 are tilted.
    DIAGONAL_PITCH = math.radians(15.0)
    TILT_MAX_Z = 0.045  # m
    # A tilted grasp holds the cube this far above its centre: at the cube width the pads' lower corners would reach below
    # the cube's bottom and, at row 0, into the table as the cube is set down. The aim goes through this raised point.
    TILT_GRASP_RAISE = 0.006  # m
    # MoveIt: the held cube is attached to this link; these links may touch it (the gripper)
    ATTACH_LINK = "end_effector_link"
    TOUCH_LINKS = ("end_effector_link", "bracelet_link", "robotiq_base_link", "robotiq_140_base_link",
                   "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_finger_pad", "left_inner_knuckle",
                   "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_finger_pad",
                   "right_inner_knuckle")
    POSE_CHANGE = (0.001, math.radians(1.0))  # m, rad: refresh() counts a cube as moved beyond this

    def __init__(self, cfg, arm, experiment_dir=None):
        """cfg: the resolved config (gr_blocks_ros.config); arm: the GrArm that plays (gr_arm.make_arm(cfg));
        experiment_dir: this experiment's folder (its files: images, data), or None."""
        self.cfg = cfg
        self.arm = arm
        self.experiment_dir = experiment_dir
        self.mode = cfg["mode"]
        self.geometry = Geometry(cfg)
        self.size = self.geometry.cube_size
        self.cubes = config_cubes(cfg, self.mode)  # {id: Cube}
        self.start_poses = start_poses(cfg, self.mode, self.geometry)
        self.board = Board(self.geometry, self.start_poses)
        self.moves = 0  # pick and places done (since choose_goal)
        self.moveit_cubes = bool(cfg.get("moveit_cubes", False))
        self.cube_padding = float(cfg.get("moveit_cube_padding", 0.0))
        self._observe_pose = None  # (position, quaternion) of end_effector_link at observe, recorded in setup()
        self.last_error = None  # the error of the last move in run(), or None

    # ================= hooks =================
    def observe_cubes(self):
        """{id: (x, y, z, yaw)} of the cubes now. Default: the board (where the moves put them)."""
        return dict(self.board.poses)

    def choose_goal(self):
        """Called after setup(); returns None to exit, anything else to start. Default: free play."""
        while True:
            print("Free play: r to reset the cubes to their starting poses, Enter to start")
            line = read_line("r / Enter (Esc to exit)> ")
            if line is None:
                return None
            if line.strip().lower() == "r":
                self.reset()
                self.show()
                continue
            if line.strip() == "":
                self.moves = 0
                return ""
            print(f"{line.strip()!r}: expected r or Enter")

    def next_move(self):
        """The next move: a Move, or (src_column, dest_column) on the grid; None to stop. Default: ask the user."""
        return self.ask_move()

    def is_done(self):
        return False

    def on_move(self, move):
        print(f"moves: {self.moves}")

    def on_finish(self):
        pass

    # ================= the run =================
    def run(self):
        """setup, choose_goal, then moves until is_done() or Esc."""
        try:
            self.setup()
        except RuntimeError as error:
            print(f"[start] giving up: {error}")
            return
        if self.choose_goal() is None:
            return
        while True:
            self.show()
            move = self.next_move()
            if move is None:
                break
            self.last_error = None
            try:
                self.execute(move)
            except (RuntimeError, ValueError) as error:  # e.g. no IK solution (out of reach), empty source column
                self.last_error = error
                print(f"move failed: {error}")
            try:
                self.refresh()
            except RuntimeError as error:
                print(f"could not update the cubes: {error}")
            self.on_move(move)
            if self.is_done():
                self.on_finish()
                break

    def execute(self, move):
        """Run one move: a Move, or (src_column, dest_column)."""
        if isinstance(move, Move):
            self.pick_and_place(move)
        else:
            self.play(*move)

    # ================= start-up, reset, the cubes in MoveIt =================
    def setup(self, scene_cubes=True):
        """Start-up, each step with a time limit and START_ATTEMPTS tries (raises RuntimeError if one keeps failing): the
        table and the ramp into MoveIt, the arm to `observe` with the gripper open, its end-effector pose recorded, then
        (scene_cubes and moveit_cubes) the cubes into MoveIt."""
        print("[start] starting the experiment: gr_blocks.launch.py must be running", flush=True)
        self._with_retry("adding the table and the riser to MoveIt", self._add_table)
        self._with_retry("moving the arm to observe", self._go_observe)
        self._observe_pose = self._with_retry("recording the observe pose", self.arm.ee_pose)  # _return_to_observe's goal
        if scene_cubes and self.moveit_cubes:
            self._with_retry("putting the cubes into MoveIt", lambda: self.refresh(force=True))
        print("[start] ready", flush=True)

    def reset(self):
        """Put every cube back at its starting pose (the arm's reset_cubes) and the board with them."""
        self._with_retry("resetting the cubes", lambda: self.arm.reset_cubes(list(self.start_poses.items())))
        self.board = Board(self.geometry, self.start_poses)
        if self.moveit_cubes:
            self._scene_add(list(self.board.poses))

    def refresh(self, force=False):
        """Take the cubes' poses from observe_cubes(); cubes that moved (or all, force) are updated in MoveIt's scene."""
        poses = self.observe_cubes()
        dist, angle = self.POSE_CHANGE
        changed = [i for i, p in poses.items() if force or i not in self.board.poses
                   or np.linalg.norm(np.subtract(p[:3], self.board.poses[i][:3])) > dist
                   or abs(wrap(p[3] - self.board.poses[i][3])) > angle]
        for i in changed:
            self.board.move(i, poses[i])
        if self.moveit_cubes and changed:
            if force:
                self._scene_clear_leftovers()
            self._scene_add(changed)

    def _scene_name(self, cube_id):
        return f"cube_{cube_id}"

    def _scene_box(self, cube_id):
        x, y, z, yaw = self.board.poses[cube_id]
        side = self.size + 2 * self.cube_padding
        return self._scene_name(cube_id), (side, side, side), (x, y, z), yaw

    def _scene_add(self, ids):
        self.arm.add_collision_boxes([self._scene_box(i) for i in ids])

    def _scene_clear_leftovers(self):
        """Remove cubes of an earlier run from MoveIt's scene (held ones detached, others not on this board removed)."""
        world, attached = self.arm.planning_scene_objects()
        mine = {self._scene_name(i) for i in self.board.poses}
        for name in attached:
            if name.startswith("cube_"):
                self.arm.detach_box(name, self.ATTACH_LINK)
        stale = [n for n in world if n.startswith("cube_") and n not in mine]
        if stale:
            self.arm.remove_collision_objects(stale)

    def _scene_attach(self, cube_id):
        name, size, center, yaw = self._scene_box(cube_id)
        self.arm.attach_box(name, size, center, yaw, self.ATTACH_LINK, self.TOUCH_LINKS)

    def _scene_detach(self, cube_id):
        name, size, center, yaw = self._scene_box(cube_id)
        self.arm.detach_box(name, self.ATTACH_LINK, size, center, yaw)

    def _add_table(self):
        """The table and the riser into MoveIt's planning scene as collision boxes (geometry.Geometry)."""
        (table_size, table_center), (ramp_size, ramp_center) = self.geometry.table_box(), self.geometry.ramp_box()
        self.arm.add_collision_boxes([("table", table_size, table_center, self.geometry.table_yaw),
                                      ("ramp", ramp_size, ramp_center)])

    def _go_observe(self):
        """Every move starts and ends here: the arm at the `observe` pose (config/poses.json), the gripper open to OPEN_MM.

        One step after the other: close the gripper, move the arm, then open the gripper. The real arm may start folded
        (Kinova's Retract pose), where open fingers reach into the arm's lower links: MoveIt then refuses to plan (start
        state in collision), and they may touch the real arm. Closed, the fingers are clear of it.
        """
        import json
        from ament_index_python.packages import get_package_share_directory
        with open(os.path.join(get_package_share_directory("gr_blocks_ros"), "config", "poses.json")) as f:
            observe = json.load(f)["observe"]
        steps = (("closing the gripper", lambda: self.arm.move_gripper_dist(0.0, 1.0), self.GRIPPER_START_TIMEOUT),
                 ("the arm's move to observe", lambda: self.arm.move_fk(observe, self.OBSERVE_FK_DURATION), self.OBSERVE_TIMEOUT),
                 ("opening the gripper", lambda: self.arm.move_gripper_dist(self.OPEN_MM, 1.0), self.GRIPPER_START_TIMEOUT))
        for name, start, timeout in steps:
            handle = start()
            if not handle.wait(timeout):  # False = timed out (raises if the move failed)
                handle.cancel()
                raise TimeoutError(f"{name} did not finish within {timeout:.0f} s")

    def _with_retry(self, label, step):
        """Run start-up step `step()` up to START_ATTEMPTS times, printing progress; returns its result."""
        for attempt in range(1, self.START_ATTEMPTS + 1):
            print(f"[start] {label} (attempt {attempt}/{self.START_ATTEMPTS}) ...", flush=True)
            try:
                result = step()
                print(f"[start] {label}: ok", flush=True)
                return result
            except (RuntimeError, TimeoutError) as error:
                print(f"[start] {label}: failed: {error}", flush=True)
        raise RuntimeError(f"{label} failed {self.START_ATTEMPTS} times. Is gr_blocks.launch.py running (with MoveIt) "
                           "in this terminal's ROS_DOMAIN_ID (and GZ_PARTITION in the sim)?")

    # ================= the user's view =================
    def label(self, cube_id):
        """What a cube shows on its front (its id when nothing else is configured)."""
        return self.cubes[cube_id].label() if cube_id in self.cubes else cube_id

    def show(self):
        """Print the grid (row 0, the table, at the bottom; columns from the left) and the stacks off the grid."""
        g = self.geometry
        if g.grid:
            grid = self.board.grid()
            width = max([len(i) for i in self.board.poses] + [1])
            for row in range(g.rows - 1, -1, -1):
                print(f"{row} | " + " ".join((grid[c][row] or ".").ljust(width) for c in range(g.columns)))
            print("    " + "-" * ((width + 1) * g.columns - 1))
            print("    " + " ".join(str(c).ljust(width) for c in range(g.columns)))
        for stack in self.board.off_grid():
            x, y, _, yaw = self.board.poses[stack[0]]
            print(f"  at x {x:.3f} y {y:+.3f} yaw {math.degrees(yaw):+.0f} deg: {' '.join(stack)} (bottom to top)")
        labels = {i: self.label(i) for i in self.board.poses if self.label(i) != i}
        if labels:
            print("  symbols: " + ", ".join(f"{i}={s}" for i, s in labels.items()))

    def ask_move(self):
        """Ask the user for a move; returns a Move, (src_column, dest_column), or None on Esc.
          SRC DEST             grid columns: the top cube of SRC onto DEST (e.g. 3 0)
          ID on ID2            cube ID on top of cube ID2
          ID to COLUMN         cube ID on top of a grid column
          ID at X Y [YAW]      cube ID on the table at x, y (m, base_link), yaw in degrees (default: as it is)
        """
        g = self.geometry
        while True:
            line = read_line("move (SRC DEST | ID on ID | ID to COLUMN | ID at X Y [YAW], Esc to exit)> ")
            if line is None:
                return None
            parts = line.split()
            try:
                if len(parts) == 2 and g.grid:
                    src, dest = int(parts[0]), int(parts[1])
                    if 0 <= src < g.columns and 0 <= dest < g.columns:
                        return src, dest
                elif len(parts) == 3 and parts[1] == "on":
                    return Move(parts[0], on=parts[2])
                elif len(parts) == 3 and parts[1] == "to" and g.grid:
                    return Move(parts[0], column=int(parts[2]))
                elif len(parts) in (4, 5) and parts[1] == "at":
                    yaw = math.radians(float(parts[4])) if len(parts) == 5 else None
                    return Move(parts[0], xy=(float(parts[2]), float(parts[3])), yaw=yaw)
            except ValueError:
                pass
            print("expected: " + (f"two columns 0-{g.columns - 1} (e.g. 3 0), or " if g.grid else "")
                  + "ID on ID, " + ("ID to COLUMN, " if g.grid else "") + "ID at X Y [YAW]")

    # ================= moves =================
    def play(self, src_column, dest_column):
        """The top cube of grid column `src_column` onto the stack of `dest_column` (on the table if it is empty)."""
        stack = self.board.column(src_column)
        if not stack:
            raise ValueError(f"column {src_column} is empty: nothing to pick")
        if len([i for i in self.board.column(dest_column) if i != stack[-1]]) >= self.geometry.rows:
            raise ValueError(f"column {dest_column} is full")
        self.pick_and_place(Move(stack[-1], column=dest_column))

    def place_pose(self, move):
        """(centre (x, y, z), yaw or None) where `move` puts its cube; raises ValueError if it cannot go there."""
        cube = move.cube
        if [move.on, move.column, move.xy].count(None) != 2:
            raise ValueError(f"move {move}: give exactly one of on, column, xy")
        if move.on is not None:
            if move.on not in self.board.poses or move.on == cube:
                raise ValueError(f"cannot put {cube} on {move.on!r}")
            if not self.board.is_clear(move.on):
                raise ValueError(f"cube {move.on} has cubes on top of it")
            x, y, z, _ = self.board.poses[move.on]
            return np.array([x, y, z + self.size + self.geometry.cube_gap]), move.yaw
        if move.column is not None:
            if not self.geometry.grid or not 0 <= move.column < self.geometry.columns:
                raise ValueError(f"no grid column {move.column}")
            row = len([i for i in self.board.column(move.column) if i != cube])
            if row >= self.geometry.rows:
                raise ValueError(f"column {move.column} is full")
            return np.array(self.geometry.cell(move.column, row)), move.yaw
        xy = np.asarray(move.xy, float)
        for stack in self.board.stacks(exclude=(cube,)):
            if np.linalg.norm(self.board.xy(stack[0]) - xy) < self.size * math.sqrt(2):
                raise ValueError(f"x {xy[0]:.3f} y {xy[1]:.3f} is taken by {' '.join(stack)}")
        return np.array([xy[0], xy[1], self.geometry.level(0)]), move.yaw

    def pick_and_place(self, move):
        """Pick cube `move.cube` and put it where `move` says.

        The arm reaches the cube along the face nearest to facing it (fold_yaw) with the gripper open, grasps it, lifts it
        straight up until it is TRANSIT_CLEARANCE above everything between source and destination, carries it in a
        straight x-y line, coming down at DESCENT_SLOPE once the tallest stack is passed but always TRANSIT_CLEARANCE
        from every cube (_transit_profile), lowers it onto its place, releases it, backs up RETREAT_M along the approach
        and goes back to observe in a straight end-effector line. A requested yaw turns the hand on the way.

        The approach is level, or tilted DIAGONAL_PITCH down for the whole move when the pick or the place is low
        (_tilted). With moveit_cubes the held cube is attached to the gripper in MoveIt, the other cubes are obstacles,
        and the lift off and the set down (where the gripper and the cube touch the cubes below) are not
        collision-checked. If a move fails, a held cube is released and the arm goes back to observe before the error
        is raised; the board then keeps the cube where it was.
        """
        cube_id = move.cube
        if cube_id not in self.board.poses:
            raise ValueError(f"no cube {cube_id!r}")
        if not self.board.is_clear(cube_id):
            raise ValueError(f"cube {cube_id} has cubes on top of it")
        x, y, z, yaw = self.board.poses[cube_id]
        cube = np.array([x, y, z])
        dest, dest_yaw = self.place_pose(move)
        turn = 0.0 if dest_yaw is None else wrap(dest_yaw - yaw)  # the hand turns the cube by this on the way
        heading = fold_yaw(yaw)
        tilted = self._tilted(cube[2]) or self._tilted(dest[2])
        approach = self._approach(tilted, heading)
        approach_dest = self._approach(tilted, heading + turn)
        checked = False if self.moveit_cubes else None  # the moves where the cubes touch: not collision-checked
        try:
            position = self._reach(cube, approach)
            self.arm.grasp(cube_id)  # close on the cube: it now keeps its place relative to the gripper
            if self.moveit_cubes:
                self._scene_attach(cube_id)
            # the end effector at the place: where it was relative to the cube at the pick (same _grasp_position)
            ee = self._grasp_position(dest, approach_dest)
            grip = position - cube  # end effector relative to the held cube's centre (turns with the hand)
            aim = self._grip_offset(approach)  # the aim goes through the grip point, so the gripper keeps its pitch
            clear = self.TRANSIT_CLEARANCE + self.size / 2
            obstacles = [(self.board.xy(s[0]), self.board.top_z(s) + clear) for s in self.board.stacks(exclude=(cube_id,))]
            for i, (xy, z_point, fraction) in enumerate(self._transit_profile(cube[:2], dest[:2], obstacles,
                                                                             self.geometry.table_z + clear)):
                point = np.array([xy[0], xy[1], z_point])
                # the first corner is straight above the source: the lift
                self._straight(point + rot_z(turn * fraction) @ grip, point + aim, collision=checked if i == 0 else None)
            above = np.array([0.0, 0.0, self.PLACE_CLEARANCE])  # straight down to just above the place, then set it down slowly
            self._straight(ee + above, dest + above + aim)
            self._straight(ee, dest + aim, duration=self.PLACE_LOWER_DURATION, collision=checked)
            self.arm.release(cube_id, self.OPEN_MM, self.GRIPPER_OPEN_FRACTION * self.TARGET_DURATION)
            self.board.move(cube_id, (*dest, yaw + turn))
            if self.moveit_cubes:
                self._scene_detach(cube_id)  # a world box again, at its new place
            self.moves += 1  # a pick and place is done once the cube is on its new place
            retreat = -self.RETREAT_M * approach_dest  # back out the way the gripper came in, before observe
            self.arm.move_ik(ee + retreat, target=dest + retreat + aim, pointing=True, straight=True,
                             duration=self.RETREAT_DURATION).wait()
            self._return_to_observe()
        except RuntimeError:
            self._recover_from_failed_move()
            raise

    def _recover_from_failed_move(self):
        try:
            self.arm.recover()  # e.g. a protective stop on the real arm (nothing to do in the sim)
        except RuntimeError as error:
            print(f"could not clear the robot's fault: {error}")
        try:
            held = self.arm.held
            if held:  # a failed move must not leave a cube held: it would block every later move
                self.arm.release(held, self.OPEN_MM, self.GRIPPER_OPEN_FRACTION * self.TARGET_DURATION)
                if self.moveit_cubes:
                    self._scene_detach(held)  # back where the board has it
        except RuntimeError as error:
            print(f"could not release the cube: {error}")
        try:
            self._return_to_observe()
        except RuntimeError as error:
            print(f"could not return to observe: {error}")

    # ================= motion helpers =================
    def _tilted(self, z):
        """True if a cube centre at height z (base_link) is reached with the tilted approach."""
        return z <= self.TILT_MAX_Z

    def _approach(self, diagonal, heading=0.0):
        """Unit approach direction (the gripper's +z) in base_link: horizontal at `heading` (rad about z, 0 = +x), or
        tilted DIAGONAL_PITCH down. The closing axis stays horizontal (perpendicular to the heading): the pads are
        parallel to the cube's side faces when the heading is the cube's folded yaw."""
        c, s = math.cos(heading), math.sin(heading)
        if not diagonal:
            return np.array([c, s, 0.0])
        p = self.DIAGONAL_PITCH
        return np.array([math.cos(p) * c, math.cos(p) * s, -math.sin(p)])

    def _grip_offset(self, approach):
        """Where the grasp holds the cube, relative to its centre: TILT_GRASP_RAISE up for a tilted approach."""
        return np.array([0.0, 0.0, self.TILT_GRASP_RAISE if approach[2] != 0 else 0.0])

    def _grasp_position(self, cube, approach):
        """End effector position that puts the pad frame where the approach line through the grip point (the cube centre,
        raised by _grip_offset when tilted) enters the cube: the front face, size / 2 / cos(p) before the grip point."""
        depth = (self.size / 2) / max(math.hypot(approach[0], approach[1]), abs(approach[2]))
        return np.asarray(cube, float) + self._grip_offset(approach) - approach * (depth + self.TCP_OFFSET)

    def _reach(self, cube, approach):
        """From observe: open the gripper and point at `cube` (its centre) along `approach`, reaching it with the pad frame
        where the approach line enters the cube. Returns the end effector position. The gripper opens to OPEN_MM within
        GRIPPER_OPEN_FRACTION of the arm's move; the last part of the way is a straight line along `approach`."""
        cube = np.asarray(cube, float)
        position = self._grasp_position(cube, approach)
        gripper = self.arm.move_gripper_dist(self.OPEN_MM, self.GRIPPER_OPEN_FRACTION * self.TARGET_DURATION)
        arm = self.arm.move_ik(position, target=cube + self._grip_offset(approach), pointing=True, align=True,
                               duration=self.TARGET_DURATION)
        arm.wait()
        gripper.wait()
        return position

    def _transit_profile(self, start_xy, end_xy, obstacles, floor):
        """Path of the held cube's centre from above `start_xy` to above `end_xy` (a straight line in x-y) as corners
        [(xy, z, fraction of the way), ...].

        obstacles: (xy, z_required) per stack, the lowest cube-centre z that keeps the held cube TRANSIT_CLEARANCE above
        it; floor: the same for the table. A stack counts while the held cube + fingers (half-width size / 2 +
        FINGER_MARGIN_Y) are within TRANSIT_CLEARANCE of its footprint (half-width size / 2). The path starts at the
        highest requirement (the lift), never climbs (it follows the highest requirement still ahead), and descends at
        DESCENT_SLOPE once the requirement ahead allows it: it only comes down after the tallest stack is passed, and
        every cube keeps at least TRANSIT_CLEARANCE vertically or horizontally.
        """
        reach = self.size / 2 + self.FINGER_MARGIN_Y + self.size / 2 + self.TRANSIT_CLEARANCE  # distance below which a stack counts
        start, end = np.asarray(start_xy, float), np.asarray(end_xy, float)
        length = float(np.linalg.norm(end - start))
        direction = (end - start) / length if length > 0 else np.zeros(2)
        s = np.linspace(0.0, length, max(2, int(round(length / 0.001)) + 1))  # 1 mm samples along the way
        points = start + s[:, None] * direction
        need = np.full(s.shape, float(floor))
        for xy, z_required in obstacles:
            near = np.linalg.norm(points - np.asarray(xy, float), axis=1) < reach
            need = np.where(near, np.maximum(need, z_required), need)
        ahead = np.maximum.accumulate(need[::-1])[::-1]  # highest requirement from here to the destination: never climb
        z = ahead.copy()
        for i in range(1, len(s)):  # descend no steeper than DESCENT_SLOPE
            z[i] = max(ahead[i], z[i - 1] - self.DESCENT_SLOPE * (s[i] - s[i - 1]))
        corners = [0]  # the samples where the slope changes
        for i in range(1, len(s) - 1):
            if abs((z[i + 1] - z[i]) - (z[i] - z[i - 1])) > 1e-6:
                corners.append(i)
        corners.append(len(s) - 1)
        # merge corners (the 1 mm sampling leaves 1 mm kinks): from each kept corner go straight to the furthest corner whose
        # straight line stays above the requirement and within 3 mm of the path; each remaining corner is one straight move
        kept = [0]
        while kept[-1] != len(s) - 1:
            first = kept[-1]
            best = next(c for c in corners if c > first)
            for c in corners:
                if c <= best:
                    continue
                line = z[first] + (z[c] - z[first]) * (s[first:c + 1] - s[first]) / (s[c] - s[first])
                if np.all(line >= ahead[first:c + 1] - 1e-9) and np.all(line <= z[first:c + 1] + 0.003):
                    best = c
            kept.append(best)
        return [(points[i], float(z[i]), float(s[i] / length) if length > 0 else 1.0) for i in kept]

    def _return_to_observe(self):
        """Back to observe after a place: a straight line of the end effector to its pose at observe (recorded in setup()),
        not a joint move, so the gripper does not sweep through the stacks. The camera is on the last link, so the same
        end-effector pose gives the same view even if the joints differ a little."""
        position, orientation = self._observe_pose
        distance = np.linalg.norm(position - self.arm.ee_pose()[0])
        arm = self.arm.move_ik(position, orientation=orientation, pointing=False, straight=True,
                               duration=max(self.MIN_MOVE_DURATION, distance / self.OBSERVE_SPEED))
        gripper = self.arm.move_gripper_dist(self.OPEN_MM, 1.0)
        arm.wait()
        gripper.wait()

    def _straight(self, position, target, duration=None, collision=None):
        """Straight line of the end effector to `position`, aiming at `target` (the aim keeps the orientation of the grasp);
        timed at TRANSIT_SPEED unless `duration` is given. Waits for it. collision: None = the arm's default."""
        if duration is None:
            distance = np.linalg.norm(np.asarray(position) - self.arm.ee_pose()[0])
            duration = max(self.MIN_MOVE_DURATION, distance / self.TRANSIT_SPEED)
        self.arm.move_ik(position, target=target, pointing=True, straight=True, duration=duration, collision=collision).wait()

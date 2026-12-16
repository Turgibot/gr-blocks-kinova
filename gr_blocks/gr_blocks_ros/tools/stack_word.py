"""Stack a word with the real arm, seeing the cubes with the Kinect (gr_blocks.launch.py and the Kinect node running,
mode real):

    python3 -m gr_blocks_ros.tools.stack_word --config RESOLVED.json [--word GUY] [--camera webcam|kinect]
                                              [--image PNG | --frames DEPTH.npy RGB.png]

The word is built as one tower, the last letter on the table, the first on top (as word_demo: GUY = Y on the table, U on
Y, G on U). Needs today's table calibration and the scene camera's: --camera webcam (default; tools/webcam_calibrate
and webcam_letters --enroll; the places from the box fitted to each stack, no depth) or --camera kinect (the Kinect
node running, a Kinect calibration and kinect_letters --enroll). "The Kinect" below is whichever reads the scene.

  1. the Kinect reads the scene once, before the arm moves: each stack's place, turn and letters (bottom to top). Every
     cube must read as a letter ("?": stop; turn or move the cube and run again),
  2. the plan (plan_word): the word's last letter is the tower's base (where it stands if it is on the table, else moved
     to a free spot first); every cube on top of a cube the word needs goes to a free spot (FREE_SPOTS, at least
     SPOT_CLEARANCE_M from every stack); then each next letter onto the tower. The plan is printed; Enter starts it,
     q quits without moving,
  3. each move as grasp_test's grasp, from straight above (straight lines at FAST_M_S, the last APPROACH_M of each
     way down at SLOW_M_S; only the first move from observe is a planned one): open, above the stack, down until the closed fingertips are
     DEPTH_MM below its top, close (a miss stops the run), straight up to the transit height (TRANSIT_M above the
     highest stack), across, down until the cube is DROP_MM above its place, open, straight up. The hand turns on the
     way so the cube lands square on the cube below (a table spot: the turn it had).
     The wrist camera (default; needs kinova_vision running and tools/wrist_calibrate): the Kinect places a cube to
     about +-5 mm (9 mm seen), the arm to about 1 mm. Before each pick, and before each place on a cube, the hand
     stops with the wrist camera straight above the cube (wrist_look's pose, at the carry height first, then down)
     and reads the top face's centre and turn (wrist_look.read_face, about 0.5 s); the hand goes down to that. A face
     not found: the Kinect's place is used (printed). The moves between the stops (the look, the grasp, the look
     below, the release) are smooth paths (arm/smooth_path.py) at FAST_M_S, the hand turned the nearest quarter turn
     (near_roll); the run starts from wherever the arm is (a planned move over the first cube) and ends at observe.
     --square in its place (slower, about 10 s a cube, no wrist camera): closing the gripper centres a cube
     across the fingers and turns it square to them, but not along them. So each pick is: close, open, up APPROACH_M,
     turn the hand a quarter, down, close again: the cube is then centred in the hand on both axes, square to it.
     The tower's base (and any stack the word is built on, not placed by the arm) is squared where it stands the same
     way (close, open, turn, close, open): its place and turn are then the hand's, not the Kinect's. A cube placed by
     the arm stands where the hand put it,
  4. the arm goes back to observe and the Kinect reads the scene again: the tower's letters are printed.
The heights come from the cube counts (count * cube size above the table), the places from the Kinect.
"""
import argparse
import math

import numpy as np

from gr_blocks_ros.tools.grasp_test import ABOVE_M, DEPTH_MM, OPEN_MM, PLANNED_MOVE_S, grasp_roll

CUBE_M = 0.045
FREE_SPOTS = [(a, c) for a in (0.10, 0.20, 0.30, 0.40) for c in (0.10, 0.20, 0.30, 0.40)]  # (along, across) m from C
SPOT_CLEARANCE_M = 0.10  # a free spot's centre at least this far from every stack's centre
TRANSIT_M = 0.10  # the held cube's bottom this far above the highest stack while carried
DROP_MM = 3.0  # the cube is let go this far above its place
FAST_M_S = 0.35  # the wrist camera's smooth paths (arm/smooth_path.py): lifts, carries, the ways down to the looks
# and to APPROACH_M above a grasp or a place
SQUARE_FAST_M_S = 0.20  # the same with --square (move_ik's evenly timed lines: 0.10, then 0.20 until 2026-12-15)
APPROACH_M = 0.03  # the last part of each way down, at SLOW_M_S
SLOW_M_S = 0.10
GRIPPER_S = 0.6  # each open (1.0 until 2026-12-15; the close is grasp's own)
TURN_S = 2.0  # the quarter turn of the hand when squaring
LOOKS = 3  # readings of the scene before a "?" stops the run
ON_TABLE_MARGIN_M = 0.015  # a stack's centre at least this far in from the table's edges, else it is not a cube on
# the table (2026-12-15: things at -53 .. -83 mm along, beside the table on the arm's side, read as "?" cubes)
REACH_M = (0.26, 0.64)  # the stacks the plan touches: their distance from the base axis (straight down the arm reaches
# about 24-66 cm, table_calibrate's reach map 2026-12-08; a cube at 74 cm: no IK solution, 2026-12-15)


def quarter_turn(roll):
    """The hand's roll a quarter turn from `roll` (in (-45, 45] deg): toward zero's other side, so it stays in
    (-135, 135] deg."""
    return roll + math.pi / 2 if roll <= 0 else roll - math.pi / 2


def near_roll(roll, ref, limit=3 * math.pi / 4):
    """roll + a whole number of quarter turns (the same grasp of a square cube), the nearest to `ref` within +-limit:
    the wrist turns at most 45 deg from where it is."""
    options = [roll + k * math.pi / 2 for k in range(-3, 4) if abs(roll + k * math.pi / 2) <= limit + 1e-9]
    return min(options, key=lambda r: abs(r - ref))


def squared_yaw(roll):
    """The turn of a cube squared by the hand at `roll` (grasp_roll's inverse, folded into (-45, 45] deg)."""
    return -((roll + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def reach_problems(moves, state, name):
    """Messages for the stacks the moves touch that lie outside REACH_M (empty: all reachable)."""
    out, seen = [], set()
    for letter, i, j in moves:
        for k in (i, j):
            r = float(np.linalg.norm(state[k]["xy"]))
            if k not in seen and not REACH_M[0] <= r <= REACH_M[1]:
                out.append(f"{name(k)} is {r * 100:.0f} cm from the arm's base axis: the arm reaches "
                           f"{REACH_M[0] * 100:.0f}-{REACH_M[1] * 100:.0f} cm; move it")
            seen.add(k)
    return out


def on_table(xy, corner, yaw, size, margin=ON_TABLE_MARGIN_M):
    """True if (x, y) (base_link) is on the table top, at least `margin` in from its edges."""
    from gr_blocks_ros.tools.table_calibrate import corner_difference
    along, across = corner_difference(xy, corner, yaw)
    return margin <= along <= size[0] - margin and margin <= across <= size[1] - margin


def find_letter(state, letter):
    """(stack index, level) of `letter` in `state` (the first one), or None."""
    for i, st in enumerate(state):
        if letter in st["letters"]:
            return i, st["letters"].index(letter)
    return None


def free_spot(state, spots_xy, clearance=SPOT_CLEARANCE_M):
    """The first of `spots_xy` (base x, y) at least `clearance` from every stack in `state`, or None."""
    for xy in spots_xy:
        if all(np.linalg.norm(np.asarray(xy) - st["xy"]) >= clearance for st in state if st["letters"]):
            return np.asarray(xy, float)
    return None


def plan_word(stacks, word, spots_xy):
    """The moves that build `word` as one tower (last letter on the table, first on top).
    stacks: [{"xy": (x, y), "yaw": rad, "letters": [bottom .. top]}]. Returns [(letter, from index, to index)] where an
    index is in the growing list of stacks (a move to a free spot adds a stack: {"xy", "yaw" None, "letters": []}), and
    the final list of stacks. Raises ValueError if the word cannot be built."""
    state = [{"xy": np.asarray(st["xy"], float), "yaw": st["yaw"], "letters": list(st["letters"])} for st in stacks]
    word = word.upper()
    if len(set(word)) != len(word):
        raise ValueError(f"{word}: a letter twice (each cube carries one letter)")
    missing = [c for c in word if find_letter(state, c) is None]
    if missing:
        raise ValueError(f"{word}: no cube with {' '.join(missing)} seen")
    moves = []

    def move_top(i, j):
        moves.append((state[i]["letters"][-1], i, j))
        state[j]["letters"].append(state[i]["letters"].pop())

    def to_free_spot(i):
        xy = free_spot(state, spots_xy)
        if xy is None:
            raise ValueError("no free spot left on the table")
        state.append({"xy": xy, "yaw": None, "letters": []})
        move_top(i, len(state) - 1)
        return len(state) - 1

    def clear_above(i, level):
        while len(state[i]["letters"]) > level + 1:
            to_free_spot(i)

    target = word[::-1]  # bottom to top
    i, level = find_letter(state, target[0])
    if level == 0:  # keep what already stands right on it
        done = 0
        while done < min(len(target), len(state[i]["letters"])) and state[i]["letters"][done] == target[done]:
            done += 1
        clear_above(i, done - 1)
        tower = i
    else:
        clear_above(i, level)
        tower, done = to_free_spot(i), 1
    for letter in target[done:]:
        i, level = find_letter(state, letter)
        clear_above(i, level)
        move_top(i, tower)
    return moves, state


def stack_with_wrist(e, t, wl, state, moves, wrist_rec, table_z, depth):
    """The moves (module doc, 3), each as smooth paths (arm.smooth_path.follow: no stop between their points) with four
    stops: the look over the cube, the grasp, the look over the cube below (or a free spot: none), the release. The
    first path starts with a planned move from wherever the arm is (not from observe)."""
    from gr_blocks_ros.arm.smooth_path import follow, tip_pose
    from gr_blocks_ros.tools.table_calibrate import ee_to_camera, gaze_tip
    images, info = wl.subscribe_wrist(e.arm, keep_every=1, max_kept=12)
    wl.wait_images(images, 1, timeout=5.0)
    if not info:
        raise RuntimeError("no wrist camera_info: is kinova_vision running?")
    frame = images[-1][1].header.frame_id
    K = wl.wrist_intrinsics(info[-1].k, wrist_rec)
    p_ee_cam = ee_to_camera(e.arm, frame)

    def wp(tip, roll, speed):
        return tip_pose(tip, roll, t.tip_m) + (speed,)

    def gaze(st, z, roll):
        return gaze_tip([*st["xy"], z], roll, p_ee_cam, t.tip_m)

    def read(st, top, what):
        found = wl.read_face(e.arm, images, K, frame, st["xy"], top, st["yaw"], settle=wl.QUICK_SETTLE_S)
        if found is None:
            print(f"  {what}: not found by the wrist camera; the Kinect's place")
            return st["xy"], st["yaw"]
        d = (found[0] - st["xy"]) * 1000
        print(f"  {what}: the wrist camera moves it {d[0]:+.1f}, {d[1]:+.1f} mm, turn "
              f"{math.degrees(found[1] - st['yaw']):+.1f} deg")
        return found

    path = []  # the points still to go before the next look: from the last release, straight up
    hand = None  # the hand's roll after the last release
    for k, (letter, i, j) in enumerate(moves):
        src, dst = state[i], state[j]
        src_top = table_z + len(src["letters"]) * CUBE_M
        dst_top = table_z + len(dst["letters"]) * CUBE_M
        highest = table_z + max(len(st["letters"]) for st in state) * CUBE_M
        carry_z = highest + TRANSIT_M + CUBE_M - depth  # the fingertips while carrying: the cube's bottom TRANSIT_M up
        high = max(src_top + ABOVE_M, carry_z)
        look_roll = grasp_roll(src["yaw"]) if hand is None else near_roll(grasp_roll(src["yaw"]), hand)
        print(f"[move {k + 1}/{len(moves)}] {letter}: looking, picking")
        if k == 0:  # from wherever the arm is: a planned move over the cube, then open
            t.go(gaze(src, high, look_roll), look_roll)
            e.arm.move_gripper_dist(OPEN_MM, GRIPPER_S).wait()
        else:
            path.append(wp(gaze(src, high, look_roll), look_roll, FAST_M_S))
        path.append(wp(gaze(src, src_top + wl.LOOK_TIP_M, look_roll), look_roll, FAST_M_S))
        follow(e.arm, path)
        src["xy"], src["yaw"] = read(src, src_top, letter)
        roll = near_roll(grasp_roll(src["yaw"]), look_roll)
        grip = np.array([*src["xy"], src_top - depth])
        follow(e.arm, [wp(grip + [0, 0, APPROACH_M], roll, FAST_M_S), wp(grip, roll, SLOW_M_S)])
        e.arm.grasp(letter)
        print(f"[move {k + 1}/{len(moves)}] {letter}: carrying")
        path = [wp([*src["xy"], carry_z], roll, FAST_M_S)]
        if dst["letters"]:  # onto a cube: look at it first
            dst_roll = near_roll(grasp_roll(dst["yaw"]), roll)
            path += [wp(gaze(dst, carry_z, dst_roll), dst_roll, FAST_M_S),
                     wp(gaze(dst, dst_top + wl.LOOK_TIP_M, dst_roll), dst_roll, FAST_M_S)]
            follow(e.arm, path)
            dst["xy"], dst["yaw"] = read(dst, dst_top, f"{dst['letters'][-1]} (below)")
            place_roll = near_roll(grasp_roll(dst["yaw"]), dst_roll)
            path = []
        else:  # a free spot: the cube keeps the hand's turn
            place_roll = roll
            path.append(wp([*dst["xy"], carry_z], place_roll, FAST_M_S))
        place = np.array([*dst["xy"], dst_top + DROP_MM / 1000 + CUBE_M - depth])
        path += [wp(place + [0, 0, APPROACH_M], place_roll, FAST_M_S), wp(place, place_roll, SLOW_M_S)]
        follow(e.arm, path)
        e.arm.release(letter, OPEN_MM, GRIPPER_S)
        dst["letters"].append(src["letters"].pop())
        dst["yaw"] = squared_yaw(place_roll)  # the closed gripper turned the cube square to it
        path = [wp(place + [0, 0, APPROACH_M], place_roll, SLOW_M_S), wp([*dst["xy"], carry_z], place_roll, FAST_M_S)]
        hand = place_roll
    follow(e.arm, path)  # up from the last release


def main():
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate as kc
    from gr_blocks_ros.tools import kinect_letters as kl
    from gr_blocks_ros.tools.table_calibrate import Toucher, corner_difference, newest_table_record, table_xy
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--word", default="GUY")
    parser.add_argument("--square", action="store_true", help="square the cubes with the gripper (no wrist camera)")
    parser.add_argument("--camera", choices=("webcam", "kinect"), default="webcam",
                        help="the camera that reads the scene (default webcam; kinect: the Kinect node running)")
    parser.add_argument("--frames", nargs=2, metavar=("DEPTH_NPY", "RGB_PNG"),
                        help="--camera kinect: saved images in place of the camera")
    parser.add_argument("--image", help="--camera webcam: a saved image in place of the camera")
    args, rest = parser.parse_known_args()
    table_path, table = newest_table_record()
    if table is None:
        print("needs a table calibration (tools/table_calibrate)")
        return
    if args.camera == "kinect":
        kinect_path, kinect = kc.newest_kinect_record()
        templates = kl.load_templates()
        if kinect is None or not templates:
            print("needs a Kinect calibration and letter templates (kinect_letters --enroll)")
            return
    else:
        from gr_blocks_ros.tools import webcam_cubes as wcu
        from gr_blocks_ros.tools import webcam_letters as wlet
        templates = kl.load_templates(wlet.templates_path())
        try:
            webcam = wcu.Camera.newest()
        except RuntimeError as error:
            print(error)
            return
        if not templates:
            print("needs the webcam's letter templates (webcam_letters --enroll)")
            return
    if not args.square:
        from gr_blocks_ros.tools import wrist_look as wl
        wrist_path, wrist_rec = wl.newest_wrist_record()
        if wrist_rec is None:
            print("no wrist camera calibration: run gr_blocks_ros.tools.wrist_calibrate (or add --square)")
            return
    tip_m = float(table["measured"]["tip_m"])
    pose = table["config"]["table"]["pose"]
    corner, yaw_t, table_z = np.array(pose["corner"]), math.radians(pose["yaw_deg"]), float(pose["z"])
    size = table["config"]["table"]["size"]

    def look_webcam():
        """As look(), from the webcam (tools/webcam_letters)."""
        import cv2
        if args.image:
            bgr = cv2.imread(args.image)
        else:
            from gr_blocks_ros.tools import webcam_view as wv
            from gr_blocks_ros.tools.webcam_calibrate import grab_median
            cams = wv.list_cameras()
            if webcam.port not in cams:
                raise RuntimeError(f"no webcam on port {webcam.port}")
            print(f"[camera] reading {wcu.FRAMES} webcam images ...")
            bgr = grab_median(cams[webcam.port], frames=wcu.FRAMES)
        seen, rejected = wlet.look(bgr, webcam, templates)
        for (x, y, w, h), score in rejected:  # touching cubes, a hand: a "?" (looked at again, then a stop)
            foot = webcam.pixel_on_plane((x + w / 2, y + h), webcam.z)
            print(f"[camera] something at pixel ({x + w // 2}, {y + h // 2}) is not a stack (fit {score:.2f})")
            seen.append({"xy": foot[:2], "yaw": 0.0, "letters": ["?"], "top": foot})
        return seen

    def look():
        """[{"xy", "yaw", "letters", "top"}] in base_link."""
        if args.camera == "webcam":
            return look_webcam()
        if args.frames:
            import cv2
            depth, rgb, K, D = (np.load(args.frames[0]).astype(float) / 1000.0, cv2.imread(args.frames[1]),
                                kc.DEFAULT_K, kc.DEFAULT_D)
        else:
            print(f"[camera] reading {kc.FRAMES} depth images from {kc.NAMESPACE} ...")
            depth, rgb, K, D, _ = kc.read_frames()
        seen, off = [], 0
        for st, letters, _ in kl.read_letters(depth, rgb, K, D, templates):
            b = kc.stack_to_base(st, kinect["measured"])
            if not on_table(b["foot"][:2], corner, yaw_t, size):
                off += 1  # the arm, its table, a hand, things beside the table
                continue
            seen.append({"xy": b["foot"][:2], "yaw": b["yaw"], "letters": letters, "top": b["top"]})
        if off:
            print(f"[camera] {off} thing(s) off the table ignored")
        return seen

    def describe(st):
        along, across = corner_difference(st["xy"], corner, yaw_t)
        return f"{along * 1000:.0f} mm along, {across * 1000:.0f} mm across from C"

    for attempt in range(1, LOOKS + 1):  # a "?" can be one bad image or a hand passing: look again
        stacks = look()
        if not any("?" in st["letters"] for st in stacks) or attempt == LOOKS:
            break
        print(f"[camera] a cube read as ?; looking again ({attempt + 1}/{LOOKS})")
    for st in stacks:
        print(f"  {' '.join(st['letters'])} (bottom to top) at {describe(st)}, turned {math.degrees(st['yaw']):+.0f} deg")
    if any("?" in st["letters"] for st in stacks):
        print("a cube did not read as a letter: turn or move it (or enrol it) and run again")
        return
    spots = [xy for xy in (table_xy(corner, yaw_t, a, c) for a, c in FREE_SPOTS)  # only those the arm reaches
             if REACH_M[0] + 0.02 <= np.linalg.norm(xy) <= REACH_M[1] - 0.02]
    try:
        moves, final = plan_word(stacks, args.word, spots)
    except ValueError as error:
        print(f"no plan: {error}")
        return
    if not moves:
        print(f"{args.word.upper()} is built already")
        return
    print(f"{args.word.upper()}: {len(moves)} moves")
    names = [f"stack {i + 1} ({describe(st)})" for i, st in enumerate(final)]
    for k, (letter, i, j) in enumerate(moves):
        print(f"  {k + 1}. {letter}: from {names[i]} onto {names[j] if j < len(stacks) else 'the table at ' + describe(final[j])}")
    problems = reach_problems(moves, final, lambda k: f"the {' '.join(final[k]['letters']) or 'free spot'} stack at "
                              f"{describe(final[k])}")
    if problems:
        print("\n".join(problems) + "\nnothing moved")
        return
    line = read_line("Enter = go, q = quit> ")
    if line is None or line.strip().lower() == "q":
        print("nothing moved")
        return

    import rclpy
    rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    from gr_blocks_ros.experiments import experiment as entry
    from gr_blocks_ros.experiments.experiment_base import Experiment
    cfg, experiment_dir = entry.load(rest)
    if cfg.get("mode") != "real":
        print("stack_word is for the real arm (mode real)")
        return
    e = Experiment(cfg, make_arm(cfg), experiment_dir)
    e.TARGET_DURATION = e.OBSERVE_FK_DURATION = PLANNED_MOVE_S
    e.OBSERVE_TIMEOUT = PLANNED_MOVE_S + 10.0
    e.TRANSIT_SPEED = SQUARE_FAST_M_S  # Toucher.go times its straight lines with it
    t = Toucher(e)
    up = np.array([0.0, 0.0, APPROACH_M])
    slow = APPROACH_M / SLOW_M_S
    t.tip_m = tip_m
    # the plan's stacks again, to follow them as they change: place, turn, letters
    # "squared": the top cube's place and turn are the hand's (squared there, or placed by the arm)
    state = [{"xy": np.asarray(st["xy"], float), "yaw": st["yaw"], "letters": list(st["letters"]), "squared": False}
             for st in stacks]
    state += [{"xy": np.asarray(st["xy"], float), "yaw": None, "letters": [], "squared": True}
              for st in final[len(stacks):]]
    depth = DEPTH_MM / 1000

    def square(xy, grip, roll, letter, hold):
        """The hand at `grip` (open, around the cube): close, open, up, a quarter turn, down, close; open again unless
        `hold`. Returns the hand's roll at the end."""
        e.arm.grasp(letter)
        e.arm.release(letter, OPEN_MM, GRIPPER_S)
        t.go(grip + up, roll, straight=True, collision=False, duration=slow)
        roll2 = quarter_turn(roll)
        t.go(grip + up, roll2, straight=True, collision=False, duration=TURN_S)
        t.go(grip, roll2, straight=True, collision=False, duration=slow)
        e.arm.grasp(letter)
        if not hold:
            e.arm.release(letter, OPEN_MM, GRIPPER_S)
        return roll2

    try:
        if not args.square:  # from where the arm is; observe only at the end
            e._with_retry("adding the table and the riser to MoveIt", e._add_table)
            stack_with_wrist(e, t, wl, state, moves, wrist_rec, table_z, depth)
            moves = []  # done
        else:
            e.setup(scene_cubes=False)
            e.arm.move_gripper_dist(OPEN_MM, GRIPPER_S).wait()
        first = True
        for k, (letter, i, j) in enumerate(moves):
            src, dst = state[i], state[j]
            if dst["letters"] and not dst["squared"]:  # the stack the cube goes on: square its top where it stands
                top = table_z + len(dst["letters"]) * CUBE_M
                roll = grasp_roll(dst["yaw"])
                grip = np.array([*dst["xy"], top - depth])
                print(f"[move {k + 1}/{len(moves)}] squaring {dst['letters'][-1]} where it stands")
                t.go([*dst["xy"], top + ABOVE_M], roll, straight=not first, collision=first)
                first = False
                t.go(grip + up, roll, straight=True, collision=False)
                t.go(grip, roll, straight=True, collision=False, duration=slow)
                roll = square(dst["xy"], grip, roll, dst["letters"][-1], hold=False)
                t.go(grip + up, roll, straight=True, collision=False, duration=slow)
                dst["yaw"], dst["squared"] = squared_yaw(roll), True
            src_top = table_z + len(src["letters"]) * CUBE_M
            dst_top = table_z + len(dst["letters"]) * CUBE_M
            highest = table_z + max(len(st["letters"]) for st in state) * CUBE_M
            carry_z = highest + TRANSIT_M + CUBE_M - depth  # the fingertips while carrying: the cube's bottom TRANSIT_M up
            roll = grasp_roll(src["yaw"])
            place_roll = grasp_roll(dst["yaw"]) if dst["yaw"] is not None else roll
            grip = np.array([*src["xy"], src_top - depth])
            place = np.array([*dst["xy"], dst_top + DROP_MM / 1000 + CUBE_M - depth])
            print(f"[move {k + 1}/{len(moves)}] {letter}: picking")
            # the first move: a planned move from observe; then a straight line from above the last place
            t.go([*src["xy"], max(src_top + ABOVE_M, carry_z)], roll, straight=not first, collision=first)
            first = False
            t.go(grip + up, roll, straight=True, collision=False)
            t.go(grip, roll, straight=True, collision=False, duration=slow)
            print(f"[move {k + 1}/{len(moves)}] {letter}: squaring in the hand")
            roll = square(src["xy"], grip, roll, letter, hold=True)
            if dst["yaw"] is None:  # a table spot: the cube keeps the hand's turn
                place_roll = roll
            t.go([*src["xy"], carry_z], roll, straight=True, collision=False)
            print(f"[move {k + 1}/{len(moves)}] {letter}: carrying")
            t.go([*dst["xy"], carry_z], place_roll, straight=True, collision=False)
            t.go(place + up, place_roll, straight=True, collision=False)
            t.go(place, place_roll, straight=True, collision=False, duration=slow)
            e.arm.release(letter, OPEN_MM, GRIPPER_S)
            t.go([*dst["xy"], carry_z], place_roll, straight=True, collision=False)
            dst["letters"].append(src["letters"].pop())
            dst["yaw"], dst["squared"] = squared_yaw(place_roll), True  # centred in the hand: it stands as placed
            src["squared"] = False  # the cube below was not squared
        print("[done] all moves made")
    except KeyboardInterrupt:
        print("\nstopped")
    except RuntimeError as error:
        print(f"\nfailed: {error}")
        if e.arm.held:
            try:
                e.arm.release(e.arm.held, OPEN_MM, 1.5)
            except RuntimeError as release_error:
                print(f"could not open the gripper: {release_error}")
    finally:
        try:
            e._go_observe()
        except RuntimeError as error:
            print(f"could not return to observe: {error}")
    if not args.frames and not args.image:
        for st in look():
            print(f"  now: {' '.join(st['letters'])} (bottom to top) at {describe(st)}")


if __name__ == "__main__":
    main()

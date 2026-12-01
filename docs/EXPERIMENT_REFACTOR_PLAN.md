# Plan: an `Experiment` base class with self-contained sub-experiments

Branch: `refactor/experiment-class` (from `feature/real-arm`). Agreed 2026-11-30.

Goal: as with `GrArm` -> `SimGrArm` / `RealGrArm`, an `Experiment` base class that collaborators inherit from and extend.
Each sub-experiment lives in its own folder (`experiments/<name>/`) with its own Python, json and other files, and cannot
harm another. Its json holds only the values it changes; everything else comes from the parent json.

## Decisions

| Question | Decision |
|---|---|
| Editing existing files | Approved for this refactor: `experiment.py`, `geometry.py`, `world.py`, `gr_blocks.launch.py`, `gr_arm.py`, `sim_gr_arm.py`, `real_gr_arm.py`, `demo.py`, `calibrate.py`, `scripts/*.sh` |
| Cube positions | Free poses `(x, y, z, yaw)`: the next experiment adds vision (exact position and orientation). The grid becomes an optional layout |
| Arm position | `(x, y)` on the table. The ramp (riser) the base sits on is kept and moves with the arm |
| Cube size | One size per experiment (`cube.size`). A sub-experiment that changes it overrides the size and adjusts the arm functions itself |
| Where experiments live | `gr_blocks/gr_blocks_ros/experiments/<name>/`, one folder each (moved from the repo root on request) |
| MoveIt collisions | The cubes are added to MoveIt's planning scene as collision boxes (step 7) |

## What exists today (and what blocks sub-experiments)

| Concern | Where | Problem |
|---|---|---|
| Game logic (vocabulary, score, word check, free play) | `experiment.py` `Experiment`, `main()` | Mixed with the motion code (`play`, `_reach`, `_transit_profile`) |
| Board | `db[column][row]` holds a letter | The letter is the cube's identity; no duplicate letters or symbol faces |
| Cube identity | `block_<letter>` (`world.py`), `/gr_blocks/attach/<letter>` (launch, `SimGrArm`), `reset_cubes` | Same |
| Cube size | `CUBE_SIZE`, `ROW_SPACING`, `FIRST_CUBE_Z` constants (`geometry.py`) | Not configurable |
| Cube look | `worlds/textures/<letter>.png` on all 6 faces (one SDF box visual) | No per-face symbols, no colour |
| Table / arm | `table_size`, `table_center`, `columns_y` in base_link; the arm at the world origin | No "arm at (x, y) on a W x D table" |
| Grid | `TOWER_X`, `COLUMN_SPACING`, `ROWS` constants | Not configurable; no free poses |
| Config | One `gr_blocks.json`; the scripts edit it in place (`set_json`), copy it to `install/`; `calibrate` writes into it | One run changes the file another relies on |
| Launch temp files | Fixed paths (`/tmp/gr_blocks_ros_world.sdf`, ...) | Two experiments overwrite each other's world |
| `demo.py` | Calls `e._add_table`, `e._go_observe`, ... | The start-up should be a public base-class method |

## Structure

```
gr_blocks/gr_blocks_ros/
  config.py            NEW  parent json + experiment json, deep merge, validation, resolved file per run
  cube.py              NEW  Cube, Face (a symbol: text or image)
  board.py             NEW  cube poses -> on / ontable / clear; tops and heights for the transit clearance
  experiment_base.py   NEW  Experiment base class (setup, reset, pick/place, hooks)
  experiment_loader.py NEW  imports experiments/<dir>/experiment.py by path, finds the Experiment subclass
  geometry.py          EDIT table, ramp, arm position, grid layout from the config
  world.py             EDIT cubes by id, per-face visuals, colour
  experiment.py        EDIT thin entry point: python3 -m gr_blocks_ros.experiments.experiment --config R --experiment DIR
experiments/
  word_game/           today's game (the default and the no-regression reference)
    experiment.py      class WordGame(Experiment)
    experiment.json    only overrides
    README.md
  _template/           a skeleton to copy
scripts/run_*.sh       EDIT take [EXPERIMENT_DIR] [key=value ...]
```

### 1. Layered config (`config.py`)
- Parent: `gr_blocks/config/gr_blocks.json`, every key with its default.
- Child: `experiments/<name>/experiment.json`, only the keys it changes.
- Merge: dicts merge recursively; lists and scalars replace. "Data maps" (dicts whose keys are data, not settings,
  e.g. `towers.sim`, `calibration`) are replaced as a whole, not merged.
- A child key the parent does not have is an error (a typo fails loudly). `_key` doc strings are allowed for known keys.
  `custom` is the one free-form section, for a subclass's own settings.
- Per-run overrides (`mode=sim`, `gui=false`, dotted keys `towers.sim={"2": "AB"}`) are applied to the result and
  never written back to a source file.
- The resolved config is written to the run folder (`$LOG_DIR/<run>/resolved.json`); the launch and the Python side
  both read it. It is also the record of what the run used.
- `calibrate` writes into the experiment's own json.

### 2. Cube (`cube.py`)
```python
@dataclass
class Face:                     # a symbol: text, or an image file (relative to the experiment folder)
    text: str | None = None
    image: str | None = None
    color: str = "black"

@dataclass
class Cube:
    id: str                     # unique ("c0"); not the letter
    color: str = "white"
    faces: dict[str, Face]      # +x -x +y -y +z -z; one Face given = all six identical (default)
    def label(self, face="+x") -> str
```
json: `"cubes": {"c0": "A", "c1": {"color": "yellow", "faces": {"all": "*", "+z": "B"}}}`; `"A"` is short for all faces A.
The size is the experiment's `cube.size`. Sim: six thin face visuals per cube (plain SDF), face images for text symbols
generated with PIL into the run folder.

### 3. Poses, board, geometry
- Every cube has a pose `(x, y, z, yaw)` in base_link. Stacking is derived: `on(a, b)`, `ontable(a)`, `clear(a)` (the
  facts of the symbolic side).
- Hook `observe_cubes() -> {id: pose}`: the base class takes the starting poses from the json and tracks them after each
  move; a vision experiment overrides only this hook.
- The grid (`tower_x`, `column_spacing`, `columns`, `rows`) is an optional `layout` that turns `"towers"` into poses.
- Geometry: `table: {size, thickness}`, `arm: {x, y}` (the base on the table), `ramp: {height, footprint}` (under the
  base, moves with it). `table_center` and `columns_y` are derived. Defaults = today's values.

### 4. Motion
- `pick(cube_id)` and `place(target)`, target = on a cube, or a table pose `(x, y, yaw)`. `play(src_col, dest_col)`
  stays as a grid wrapper.
- The grasp follows the cube's yaw: approach through the face most nearly facing the arm (yaw folded into +-45 deg),
  the fingers close on the two side faces (`move_ik(..., roll=...)`, `_aim_quaternion`). The cube is set down with the
  yaw the hand gives it, or the one the target asks for.
- Transit: a straight xy path from source to destination; the clearance counts every cube within reach of the path
  (today: along y, neighbouring columns only). On the grid layout it reduces to today's path.
- Motion constants (`OPEN_MM`, `TILT_MAX_Z`, `TILT_GRASP_RAISE`, clearances, speeds, ...) become class attributes, so a
  sub-experiment overrides them or methods such as `_grasp_position` and `_reach`.

### 5. Cubes in MoveIt's planning scene
- Every cube not held is a collision box at its pose (with its yaw; `add_collision_boxes` gets an orientation and a
  remove). The scene is updated from `observe_cubes()` after start-up, after each move and after a reset.
- Picking: the target cube is removed from the world objects before the final straight approach (the pads touch it),
  then attached to the gripper (`AttachedCollisionObject` on the gripper link, touch links = the finger links) while it
  is held, so MoveIt plans the carry with it.
- Placing: the held cube touches the cube below (0.5 mm gap) or the table on the last lowering. That segment runs with
  the target's support allowed to touch (allowed collision matrix entry or a small padding), then the cube is detached
  and re-added as a world box at its new pose.
- Risk: very small gaps (45 mm between grid columns, fingers 20 mm beside the held cube) may make IK or straight lines
  fail where they succeed today. Checked on the grid layout first; a padding setting (`moveit_cube_padding`, default 0)
  stays configurable.

### 6. `Experiment` base class (`experiment_base.py`)
```python
class Experiment:
    def __init__(self, cfg, arm, experiment_dir)
    def setup(self)            # table, ramp, cubes -> MoveIt; observe; record the observe pose
    def reset(self)            # cubes and state back to the start
    def run(self)              # setup -> choose_goal -> repeat(next_move, play, on_move) until is_done -> on_finish
    # hooks
    def observe_cubes(self)    # default: the tracked poses
    def choose_goal(self)      # default: None (free play)
    def next_move(self)        # default: ask the user
    def is_done(self)          # default: False
    def on_move(self, move, cube)
    def on_finish(self)
```
`WordGame(Experiment)`: vocabulary, score, word check (today's game). `Demo(WordGame)`: `next_move` from the BFS plan.

### 7. Isolation
- Own folder: `.py`, `.json`, face images, README, optional `poses.json` override.
- The loader imports `experiments/<dir>/experiment.py` by path under a module name unique per folder; experiments are
  not installed into the package (no rebuild, no shared state).
- Per-run temp files (world SDF, GUI config, controllers YAML) go in the run folder; nothing writes shared files.
- Differences in arm behaviour go through config passed to `make_arm` or subclass overrides, not edits to `GrArm`.

### 8. Scripts and launch
`scripts/run_sim.sh [EXPERIMENT_DIR] [key=value ...]` (default `experiments/word_game`; same for run_real, run_demo,
run_calibrate). `run_common.sh` stops editing the source json: it resolves the config into the run folder, then
`ros2 launch gr_blocks_ros gr_blocks.launch.py config:=<resolved.json>` and
`python3 -m gr_blocks_ros.experiments.experiment --config <resolved.json> --experiment DIR`. Without `config:=` the launch reads
the installed json as today.

## Steps (one commit each, each verified before the next)

Tests run on ROS domains other than 78 (78 drives the real arm), on domains checked to be empty.

1. `config.py`: merge, validation, overrides, resolved file, CLI; unit tests without ROS.
   Check: with no experiment the resolved config equals today's `gr_blocks.json`.
2. Geometry from config (table, ramp, arm position, grid layout).
   Check: cell centres, `table_box()`, `ramp_box()` identical to today's for every cell.
3. `Cube` / `Face`, single size; cube ids instead of letters through `world.py`, the weld plugins, `SimGrArm`, `RealGrArm`.
   Check: the generated `word_game` world differs from today's only in model names.
4. Per-face visuals and PIL face images. Check: one mixed-face cube in Gazebo.
5. Cube poses instead of the grid; derived `on` / `ontable` / `clear`; `observe_cubes` hook.
   Check: on the grid layout the facts match the old db for random boards.
6. Yaw-aware grasp, general xy transit.
   Check: on the grid layout the waypoints equal today's `play`; a cube at 20 deg yaw is picked and placed in the sim.
7. Cubes in MoveIt's planning scene (world boxes, attach while held, the place contact).
   Check: today's `word_game` moves still plan and run in the sim; a move through a cube is refused by MoveIt.
8. Split out the `Experiment` base; `experiments/word_game`, `demo` as a subclass, `_template`, the loader.
9. Scripts and launch take `EXPERIMENT_DIR`; run folder for the resolved config and temp files.
10. End to end in the sim: `word_game` plays the same moves as today; a second experiment (other table, arm position,
    cube size, rotated cubes, symbol faces) runs; `word_game` runs again unchanged.

## Status (2026-11-30, end of the first session)

All ten steps are done on `refactor/experiment-class`; nothing is pushed. Commits, oldest first: the plan + config.py;
geometry from the config; cubes with ids; per-face visuals + board + launch `config:=`; a sim gripper fix; the base
class + experiments + MoveIt cubes; the scripts. A collaborator's guide is `gr_blocks/gr_blocks_ros/experiments/README.md`.

Verified:
- `python3 -m pytest gr_blocks/test`: 97 tests. `test_regression.py` compares with `test/baseline.json`, made at
  c6852c0 (`make_baseline.py`): cells, MoveIt boxes, the world's cubes, and all 1032 arm calls of 90 random moves are
  the same (with `moveit_cubes` off; with it on, the same motion plus attach/detach and two unchecked segments).
- Sim, headless, own ROS domain and GZ_PARTITION: word_game through `run_sim.sh` (HER in 3 moves, 10/10); 6 grid moves
  with the cubes in MoveIt, cubes in their cells in Gazebo; `_template` (other table, arm position, 40 mm cubes,
  symbols, rotated cubes, a requested yaw) reaches its goal, Gazebo agrees with the board, the wrist camera shows the
  symbols; face images upright on all six faces (`test/render_faces.py`).
- Real-arm code path on Kortex mock hardware only (`run_demo.sh GUY use_fake_hardware=true`): GUY in 3 moves.

Not verified: anything on the real arm. To check tomorrow: `run_real.sh word_game` (the cubes in MoveIt on the real arm:
if moves are refused that worked before, `moveit_cubes=false` restores the old behaviour); `run_calibrate.sh` (now writes
into the parent json without an experiment, or into the experiment's json with one).

Found on the way:
- Sim gripper (fixed, sim only): closed to its 0.7 rad limit, finger_joint jammed closed until an arm move freed it, so
  the first moves after start-up ran with closed fingers. Capped at 0.6 rad.
- MoveIt refuses moves whose fingers would hit a neighbouring cube (measured: 16.6 mm into it); before, the arm would
  have pushed that cube. Places near the base (x 0.62 with the tilted approach) cannot return to observe in a straight
  line, with or without the cubes in MoveIt (a reach limit, not new).
- Not changed (needs your OK, outside the approved files): `package.xml` should declare `python3-pil` (textures.py);
  `docs/REAL_ARM.md`'s dry run (`python3 -m gr_blocks_ros.experiments.experiment` without arguments) now runs the base class (free
  play) with the installed json, not the word game.

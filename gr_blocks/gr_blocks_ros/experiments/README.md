# Experiments

An experiment is a folder here. It inherits everything from the base class `Experiment`
(`gr_blocks/gr_blocks_ros/experiments/experiment_base.py`) and from the parent config (`gr_blocks/config/gr_blocks.json`), and
changes only what it needs. One experiment cannot affect another: each has its own folder, and a run never writes to
a shared file.

| Folder | What it is |
|---|---|
| `word_game/` | The paper's word game (pick a word, build it, get a score). The default of `run_sim.sh` and `run_real.sh` |
| `word_demo/` | The arm builds a word by itself (`run_demo.sh WORD`) |
| `_template/` | A skeleton to copy; also a working example (another table, 40 mm cubes, symbols, rotated cubes, a goal) |

## Make one

```
scripts/new_experiment.sh                     # asks for a name, creates experiments/<name>/ with quick-start files
scripts/new_experiment.sh my_experiment       # or give the name
scripts/run_sim.sh my_experiment              # Gazebo
scripts/run_real.sh my_experiment             # the real arm
scripts/run_sim.sh my_experiment gui=false    # any config value, for this run only
```

The new folder runs as it is (free play until a goal in its json holds). For a fuller example (another table, 40 mm
cubes, symbols, rotated cubes) copy `_template` instead: `cp -r gr_blocks/gr_blocks_ros/experiments/_template
gr_blocks/gr_blocks_ros/experiments/my_experiment`.

A folder holds:

- `experiment.json`: **only the values that differ** from `gr_blocks.json`. Nested values merge key by key
  (`{"table": {"size": [1.0, 0.8]}}` keeps the table's thickness); lists and single values replace. `towers.<mode>`,
  `placed.<mode>`, `cubes` and `calibration` are replaced as a whole. A key `gr_blocks.json` does not have is an
  error (typos fail loudly), except in `custom`, which is yours. `_key` is a note on `key`; `_comment` goes anywhere.
- `experiment.py` (optional): one subclass of `Experiment`. Without it the base class runs (free play).
- anything else it needs (images for faces, data). Helper modules it imports should have names that will not clash
  (e.g. `my_experiment_helpers.py`).

## The config, in short (see the `_key` notes in gr_blocks.json)

| Key | What |
|---|---|
| `table` | `size` [x, y], `thickness` (m) |
| `arm.position` | where base_link stands relative to the table's centre (m, robot x forward, y left) |
| `ramp` | the riser under the base: `height`, `footprint`; it moves with the arm |
| `cube` | `size` (one per experiment), `gap` under a cube put down |
| `layout` | `grid` (`tower_x`, `columns`, `columns_y`, `column_spacing`, `rows`) or `none` |
| `cubes` | id -> symbol on all faces, or `{"faces": {"all": .., "+z": .., "-x": {"image": "f.png"}}, "color": ..}` |
| `towers` | per mode: grid column -> cube ids bottom to top (a string = one id per character) |
| `placed` | per mode: id -> `{"xy": [x, y], "yaw": deg}` on the table, or `{"on": id}` |
| `moveit_cubes` | the cubes as obstacles in MoveIt (default true), `moveit_cube_padding` |
| `custom` | free-form, for your experiment's code |

A cube's id is its name everywhere (letters, digits, `_`); a cube not listed in `cubes` shows its id on every face,
so `"towers": {"sim": {"2": "HER"}}` is three cubes H, E, R. Two cubes with the same symbol need two ids:
`"cubes": {"A1": "A", "A2": "A"}`. Faces: `-x` faces the robot at yaw 0, `+z` is the top.

## The class, in short

```python
from gr_blocks_ros.experiments.experiment_base import Experiment, Move

class MyExperiment(Experiment):
    OPEN_MM = 65.0                       # motion constants are class attributes

    def observe_cubes(self): ...         # {id: (x, y, z, yaw)} now; default: where the moves put them (override for vision)
    def choose_goal(self): ...           # before the first move; None exits
    def next_move(self): ...             # Move(cube, on=.. | column=.. | xy=(x, y), yaw=..), or (src, dest) columns; None stops
    def is_done(self): ...               # e.g. ("on", "A", "B") in self.board.facts()
    def on_move(self, move): ...         # after each move; self.last_error is its error or None
    def on_finish(self): ...
```

Useful state: `self.board` (poses, `facts()`, `stacks()`, `grid()`), `self.cubes` (faces, `label()`), `self.geometry`,
`self.cfg` (the resolved config, incl. `custom`), `self.moves`, `self.arm` (the `GrArm`). Methods: `pick_and_place(Move)`,
`play(src, dest)`, `reset()`, `refresh()`, `show()`, `ask_move()`.

Things to know:

- The arm reaches a cube through the face nearest to facing it (its yaw folded into ±45°) and carries it at that
  heading unless the `Move` asks for a yaw. Low places use a tilted approach (`TILT_MAX_Z`).
- With `moveit_cubes`, MoveIt refuses a move whose fingers would hit another cube ("straight line only N%
  feasible"). Leave room around a path (a finger reaches about 6 cm to each side of the cube's centre line).
  Places too close to the base (x below ~0.7 m with the tilted approach) may not be reachable at all.
- `reset()` teleports the cubes in the sim and asks you to rebuild them by hand on the real arm.

## Tests

`python3 -m pytest gr_blocks/test` (ROS sourced, package built; nothing is started): the config, cubes, board, world,
the base class against the pre-refactor baseline (`test_regression.py`), and whole runs of every experiment here with
a fake arm (`test_experiments.py`, which also checks that every folder's config resolves for both modes).

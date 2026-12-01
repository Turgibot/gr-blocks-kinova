"""Create a new experiment folder with quick-start files (scripts/new_experiment.sh runs this):

    python3 new_experiment.py [NAME] [--dir EXPERIMENTS_DIR]

Asks for the name if it is not given. Spaces become "_"; letters, digits, "_" and "-" are allowed; the name may not
start with "_" (reserved for _template and Python's __pycache__) or name an existing folder. Writes
<EXPERIMENTS_DIR>/<name>/: experiment.py (a subclass of Experiment with every hook), experiment.json (only a goal in
"custom"; everything else is inherited from gr_blocks.json) and README.md. Nothing else is changed.

No ROS and no package imports: it runs from the source tree before the package is built.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.normpath(os.path.join(HERE, "..", "experiments"))
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def clean_name(raw):
    """The folder name for `raw`: trimmed, runs of white space -> "_". Raises ValueError if it is not allowed."""
    name = re.sub(r"\s+", "_", raw.strip())
    if not name:
        raise ValueError("the name is empty")
    if name.startswith("_"):
        raise ValueError(f"'{name}': a name may not start with '_' (reserved for _template and __pycache__)")
    if not NAME_OK.fullmatch(name):
        raise ValueError(f"'{name}': use only letters, digits, '_' and '-'")
    return name


def class_name(name):
    """my-first_exp -> MyFirstExpExperiment (a valid Python class name)."""
    words = [w for w in re.split(r"[_-]+", name) if w]
    base = "".join(w[:1].upper() + w[1:] for w in words)
    if base[:1].isdigit():
        base = "E" + base
    return base + "Experiment"


EXPERIMENT_PY = '''"""{name}: TODO one line on what this experiment does.

Quick start: as created, it is free play (type moves) that ends when the goal in experiment.json's "custom.goal" holds
(sim: H on L, one move: "H on L" or "2 3"; real: G on Y). Run it with

    scripts/run_sim.sh {name}
    scripts/run_real.sh {name}

Everything not overridden here is inherited from Experiment (gr_blocks_ros/experiments/experiment_base.py): start-up,
motion, the MoveIt scene, the board. Each hook below shows the base behaviour; change the ones you need and delete the
rest. The guide: gr_blocks/gr_blocks_ros/experiments/README.md.
"""
from gr_blocks_ros.experiments.experiment_base import Experiment, Move  # noqa: F401 (Move: for next_move)


class {cls}(Experiment):
    # Motion constants are class attributes; redefine one to change it for this experiment, e.g.:
    # OPEN_MM = 65.0

    def __init__(self, cfg, arm, experiment_dir=None):
        super().__init__(cfg, arm, experiment_dir)
        # experiment.json: "custom": {{"goal": {{"sim": [...], "real": [...]}}}} (or one list for both modes)
        goal = cfg.get("custom", {{}}).get("goal", {{}})
        self.goal = tuple(goal.get(cfg.get("mode", "sim"), ())) if isinstance(goal, dict) else tuple(goal)

    def observe_cubes(self):
        """{{id: (x, y, z, yaw)}} of the cubes now. Base: where the moves put them. Override to measure (a camera)."""
        return super().observe_cubes()

    def choose_goal(self):
        """Before the first move; return None to exit. Base: free play (Enter to start, r to reset the cubes)."""
        print(f"goal: {{' '.join(self.goal) or 'none (free play until Esc)'}}")
        return super().choose_goal()

    def next_move(self):
        """The next move, or None to stop. Base: ask the user. Return e.g.
        Move("H", on="L"), Move("H", column=5), Move("H", xy=(0.75, 0.10), yaw=30), or (src_column, dest_column)."""
        return super().next_move()

    def is_done(self):
        """True ends the run. self.board.facts() holds ("on", a, b), ("ontable", a), ("clear", a)."""
        return bool(self.goal) and self.goal in self.board.facts()

    def on_move(self, move):
        """After each move; self.last_error is the move's error (or None). Base: prints the move count."""
        super().on_move(move)

    def on_finish(self):
        """After the last move (also after Esc)."""
        self.show()
        if self.goal and self.is_done():
            print(f"{{' '.join(self.goal)}} holds after {{self.moves}} moves.")
'''

EXPERIMENT_JSON = '''{{
  "_comment": "{name}: only the values this experiment changes; everything else comes from gr_blocks/config/gr_blocks.json (see its _key notes). A key the parent does not have is an error, except inside custom. Examples: \\"table\\": {{\\"size\\": [1.0, 0.8]}}, \\"cube\\": {{\\"size\\": 0.04}}, \\"towers\\": {{\\"sim\\": {{\\"2\\": \\"HER\\"}}}}, \\"placed\\": {{\\"sim\\": {{\\"X\\": {{\\"xy\\": [0.75, 0.1], \\"yaw\\": 30}}}}}}. A working example of each: experiments/_template/experiment.json.",

  "custom": {{"goal": {{"sim": ["on", "H", "L"], "real": ["on", "G", "Y"]}}}},
  "_custom": "this experiment's own settings (free-form): goal = the fact that ends the run, per mode"
}}
'''

README_MD = '''# {name}

TODO: what this experiment does and why.

## Run

```
scripts/run_sim.sh {name}                 # Gazebo
scripts/run_real.sh {name}                # the real arm
scripts/run_sim.sh {name} gui=false       # any config value, for this run only
```

As created it is free play: type moves (`SRC DEST`, `ID on ID`, `ID to COLUMN`, `ID at X Y [YAW]`) until the goal in
`experiment.json` holds (sim: `H on L`; real: `G on Y`), or Esc.

## Files

- `experiment.py`: `{cls}(Experiment)`, with every hook (`observe_cubes`, `choose_goal`, `next_move`, `is_done`,
  `on_move`, `on_finish`) showing the base behaviour. Change what you need, delete the rest.
- `experiment.json`: only the values that differ from `gr_blocks/config/gr_blocks.json`; your own settings go in
  `custom`.
- Put anything else it needs here (face images, data). Name helper modules so they will not clash with other
  experiments' (e.g. `{name_py}_helpers.py`).

The guide (config keys, the class, things to know): `gr_blocks/gr_blocks_ros/experiments/README.md`. A fuller example:
`experiments/_template` (another table, 40 mm cubes, symbols, rotated cubes). Tests: `python3 -m pytest gr_blocks/test`
also checks this folder (its config resolves, its class loads).
'''


def create(name, experiments_dir=EXPERIMENTS):
    """Write the folder for `name` (already clean) under `experiments_dir`; returns its path."""
    folder = os.path.join(experiments_dir, name)
    if os.path.exists(folder):
        raise FileExistsError(f"{folder} already exists")
    values = {"name": name, "cls": class_name(name), "name_py": name.replace("-", "_")}
    os.makedirs(folder)
    for file, text in (("experiment.py", EXPERIMENT_PY), ("experiment.json", EXPERIMENT_JSON),
                       ("README.md", README_MD)):
        with open(os.path.join(folder, file), "w") as f:
            f.write(text.format(**values))
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description="Create a new experiment folder with quick-start files.")
    ap.add_argument("name", nargs="*", help="the experiment's name (asked for if missing; spaces become _)")
    ap.add_argument("--dir", default=EXPERIMENTS, help="where experiments live (default: %(default)s)")
    args = ap.parse_args(argv)
    raw = " ".join(args.name)
    while True:
        if not raw:
            try:
                raw = input("experiment name: ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 1
        try:
            name = clean_name(raw)
            if os.path.exists(os.path.join(args.dir, name)):
                raise ValueError(f"'{name}' already exists in {args.dir}")
            break
        except ValueError as e:
            print(e)
            if args.name:  # given on the command line: no prompt
                return 1
            raw = ""
    folder = create(name, args.dir)
    print(f"created {folder}/ (experiment.py: {class_name(name)}, experiment.json, README.md)")
    print(f"run it:  scripts/run_sim.sh {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

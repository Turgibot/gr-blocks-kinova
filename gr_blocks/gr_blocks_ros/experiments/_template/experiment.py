"""_template: copy this folder to start an experiment (experiments/<your_name>/), then change what you need.

This one is also a working example: a 1.0 x 0.8 m table, the arm elsewhere on it, 40 mm cubes with symbols, two on the
grid and three off it, turned. You move the cubes (SRC DEST, ID on ID, ID to COLUMN, ID at X Y [YAW]; e.g. heart on
arrow, star at 0.75 -0.12 0, two at 0.74 0.12 0, one on two); the run ends when
the fact in "custom.goal" holds (default: cube one on cube two, so the tower has to be rebuilt the other way round).

    scripts/run_sim.sh _template

Everything not overridden here is inherited from Experiment (gr_blocks_ros/experiments/experiment_base.py): the start-up, the
motion, the MoveIt scene, the board. Each hook below shows the base behaviour; delete the ones you do not change.
"""
from gr_blocks_ros.experiments.experiment_base import Experiment


class TemplateExperiment(Experiment):
    # Motion constants are class attributes; redefine one to change it for this experiment, e.g. a narrower opening
    # for the 40 mm cubes (the base opens to 70 mm for 45 mm cubes):
    OPEN_MM = 65.0

    def __init__(self, cfg, arm, experiment_dir=None):
        super().__init__(cfg, arm, experiment_dir)
        self.goal = tuple(cfg.get("custom", {}).get("goal", ("on", "one", "two")))  # this experiment's own setting

    # def observe_cubes(self):
    #     """{id: (x, y, z, yaw)} now. Override to measure them (e.g. a camera); the base trusts its own moves."""
    #     return super().observe_cubes()

    def choose_goal(self):
        print(f"goal: {' '.join(self.goal)}")
        return super().choose_goal()  # free play: Enter to start, r to reset

    # def next_move(self):
    #     """A Move (experiment_base.Move), (src_column, dest_column), or None to stop. The base asks the user."""
    #     return super().next_move()

    def is_done(self):
        return self.goal in self.board.facts()  # ("on", a, b), ("ontable", a), ("clear", a)

    # def on_move(self, move):
    #     """After each move; self.last_error is the move's error (or None)."""
    #     super().on_move(move)

    def on_finish(self):
        self.show()
        print(f"{' '.join(self.goal)} holds after {self.moves} moves.")

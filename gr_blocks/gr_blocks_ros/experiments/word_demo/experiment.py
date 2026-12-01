"""WordDemo: the arm builds a word by itself ("custom": {"word": ...}; scripts/run_demo.sh WORD).

Start-up, the cubes reset to their starting towers (built by hand on the real arm, teleported in the sim), then the
shortest sequence of pick and places that builds the word in one column (the last letter on the table, the first on
top; GUY: Y on the table, U on Y, G on U), found by a breadth-first search over the board (gr_blocks_ros.experiments.demo_planner.plan),
played move by move. A failed move stops the demo.
"""
from gr_blocks_ros.experiments.demo_planner import plan
from gr_blocks_ros.experiments.experiment_base import Experiment, read_line


class WordDemo(Experiment):
    def __init__(self, cfg, arm, experiment_dir=None):
        super().__init__(cfg, arm, experiment_dir)
        self.word = str(cfg.get("custom", {}).get("word", "GUY")).upper()
        self.plan = []
        self.stopped = False

    def choose_goal(self):
        """Reset the cubes, plan the word, ask to start; None if it cannot be built or on Esc."""
        try:
            self.reset()
        except RuntimeError as error:
            print(f"[start] giving up: {error}")
            return None
        self.show()
        columns = [tuple(self.label(i) for i in column if i is not None) for column in self.board.grid()]
        try:
            moves = plan(columns, self.word, self.geometry.rows)
        except RuntimeError as error:
            print(f"no plan for {self.word}: {error}")
            return None
        if moves is None:
            print(f"{self.word} cannot be built from the cubes on the board")
            return None
        print(f"{self.word}: {len(moves)} moves: " + ", ".join(f"{s} {d}" for s, d in moves))
        if read_line("Enter to start the demo (Esc to exit)> ") is None:
            return None
        self.plan = list(moves)
        self.moves = 0
        self.total = len(moves)
        return self.word

    def next_move(self):
        if self.stopped or not self.plan:
            return None
        move = self.plan.pop(0)
        print(f"move {self.total - len(self.plan)}/{self.total}: {move[0]} {move[1]}")
        return move

    def on_move(self, move):
        if self.last_error is not None:
            print("Demo stopped; the arm is back at observe.")
            self.stopped = True

    def is_done(self):
        return not self.stopped and not self.plan

    def on_finish(self):
        self.show()
        print(f"{self.word} is built in {self.moves} moves.")

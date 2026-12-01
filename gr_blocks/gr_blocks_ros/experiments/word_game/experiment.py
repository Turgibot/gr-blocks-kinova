"""WordGame: the game of the paper's block world. Pick a word of the paper's vocabulary (data/blockworld.json: HER, MOTHER,
MASTER, ...); you then type the moves until one column spells it, as in the paper: from the table up the word's letters
last to first (the last letter on the table, the first on top; HER: R on the table, E on R, H on E).

Score: each pick and place is one move. A word built in its minimal number of moves (from the starting towers) scores
MAX_SCORE; every move beyond the minimum takes one point off, down to 0:  score = max(0, MAX_SCORE - max(0, moves - minimum)).

"free_play": true (gr_blocks.json) plays the base Experiment instead: no word, no score, only the moves you type.
"""
import json
import os

from ament_index_python.packages import get_package_share_directory

from gr_blocks_ros.experiments.experiment_base import Experiment, read_line


def load_vocabulary():
    """The words of the paper (the goals in data/blockworld.json), each with its minimal number of pick-and-place moves from
    the starting towers: {word: minimum}. The paper's cost_one_agent counts the classical actions (pick-up/unstack +
    put-down/stack), two per pick and place, so minimum = cost_one_agent / 2 (HER: 6 -> 3)."""
    with open(os.path.join(get_package_share_directory("gr_blocks_ros"), "data", "blockworld.json")) as f:
        return {word: cost["cost_one_agent"] // 2 for word, cost in json.load(f)["goals"].items()}


class WordGame(Experiment):
    MAX_SCORE = 10

    def __init__(self, cfg, arm, experiment_dir=None):
        super().__init__(cfg, arm, experiment_dir)
        self.free_play = bool(cfg.get("free_play", False))
        self.vocabulary = {} if self.free_play else load_vocabulary()
        self.word = None

    def score(self):
        """MAX_SCORE for the word built in its minimal moves, one point less per extra move, never below 0."""
        return max(0, self.MAX_SCORE - max(0, self.moves - self.vocabulary[self.word]))

    def choose_goal(self):
        """Ask for a word of the vocabulary, or r to put the cubes back in their starting towers; None on Esc."""
        if self.free_play:
            return super().choose_goal()
        while True:
            print("Pick a word (minimal moves):", ", ".join(f"{w} ({n})" for w, n in self.vocabulary.items()))
            print("or r to reset the cubes to the starting towers")
            line = read_line("word / r (Esc to exit)> ")
            if line is None:
                return None
            word = line.strip().upper()
            if word == "R":
                self.reset()
                self.show()
                continue
            if word in self.vocabulary:
                self.word = word
                self.moves = 0
                print(f"{word}: minimum {self.vocabulary[word]} moves for {self.MAX_SCORE} points, one point less per extra move")
                return word
            print(f"{word!r} is not in the vocabulary")

    def is_done(self):
        """True when a column spells the word (by the symbols on the cubes' fronts), the last letter on the table."""
        if self.free_play:
            return False
        letters = list(reversed(self.word))
        return any([self.label(i) if i else None for i in column[:len(letters)]] == letters for column in self.board.grid())

    def on_move(self, move):
        if self.free_play:
            return super().on_move(move)
        print(f"moves: {self.moves} (minimum {self.vocabulary[self.word]})")

    def on_finish(self):
        self.show()
        print(f"{self.word} is built in {self.moves} moves (minimum {self.vocabulary[self.word]}). "
              f"Score: {self.score()} / {self.MAX_SCORE}. Game over.")

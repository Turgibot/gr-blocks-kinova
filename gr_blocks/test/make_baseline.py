"""Writes test/baseline.json: what the code before the experiment refactor (commit c6852c0) produced, for the no-regression
tests. Run once, at that code (it imports the old modules):  python3 gr_blocks/test/make_baseline.py

  cells:  Geometry.cell(column, row) for every cell; table_box, ramp_box
  world:  world_sdf of the sim's towers
  plays:  per mode, a seeded random sequence of moves and, per move, every call play() made to the arm (FakeArm)
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from fake_arm import FakeArm  # noqa: E402
from gr_blocks_ros import experiment as ex  # noqa: E402
from gr_blocks_ros.geometry import ROWS, Geometry, towers  # noqa: E402
from gr_blocks_ros.world import world_sdf  # noqa: E402

TEXTURES = os.path.join(HERE, "..", "worlds", "textures")
CFG = os.path.join(HERE, "..", "config", "gr_blocks.json")
SEED = {"sim": 1, "real": 2}
MOVES = {"sim": 60, "real": 30}


def random_moves(db, n, rng, columns):
    """n valid (src, dest) moves on a copy of the board, plus the board after each (to choose the next)."""
    board = [[c for c in column if c] for column in db]
    moves = []
    for _ in range(n):
        src = rng.choice([c for c in range(columns) if board[c]])
        dest = rng.choice([c for c in range(columns) if len(board[c]) < ROWS or c == src])
        board[dest].append(board[src].pop())
        moves.append((src, dest))
    return moves


def main():
    with open(CFG) as f:
        cfg = json.load(f)
    geometry = Geometry(cfg)
    out = {"cells": [[list(geometry.cell(c, r)) for r in range(ROWS)] for c in range(geometry.columns)],
           "table_box": geometry.table_box(), "ramp_box": geometry.ramp_box(),
           "world": world_sdf(geometry, towers(cfg, "sim"), TEXTURES), "plays": {}}
    for mode in ("sim", "real"):
        arm = FakeArm()
        e = ex.Experiment(arm, geometry, towers(cfg, mode), free_play=True)
        e._observe_pose = arm.ee_pose()
        moves = random_moves(e._db, MOVES[mode], random.Random(SEED[mode]), geometry.columns)
        traces = []
        for move in moves:
            arm.calls = []
            e.play(*move)
            traces.append({"move": list(move), "calls": arm.calls})
        errors = []
        for move in [(c, 0) for c in range(geometry.columns) if not e._db[c][0]][:1]:
            try:
                e.play(*move)
            except ValueError as error:
                errors.append({"move": list(move), "error": str(error)})
        out["plays"][mode] = {"towers": [list(t) for t in towers(cfg, mode)], "moves": traces, "errors": errors,
                              "final": e._db}
    with open(os.path.join(HERE, "baseline.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("written", os.path.join(HERE, "baseline.json"))


if __name__ == "__main__":
    main()

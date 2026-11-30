"""Demo: the arm builds a word by itself. python3 -m gr_blocks_ros.demo [WORD]   (default GUY; gr_blocks.launch.py running)

Uses the game's Experiment (make_experiment: the mode, towers and table of gr_blocks.json): start-up, the starting
towers (built by hand on the real arm, teleported in the sim), then the shortest sequence of pick and places that
builds WORD in one column (as in the game: the last letter on the table, the first on top; GUY: Y on the table, U on Y,
G on U), found by a breadth-first search over the board, played move by move with Experiment.play.
"""
import sys
from collections import deque

import rclpy

from gr_blocks_ros import experiment as ex


MAX_STATES = 200000  # the search gives up beyond this many boards (12 cubes in 9 columns, the sim's, is far more)


def plan(columns, word, rows=9):
    """Shortest list of (src, dest) moves from `columns` (tuple per column of its letters, bottom to top) to a board where
    one column holds `word` reversed from the table up; among the shortest, destinations near the source come first (short
    sideways moves). None if it cannot be built (missing letters); raises RuntimeError if the board is too big to search."""
    goal = tuple(reversed(word))
    if sorted(goal) != sorted(c for column in columns for c in column if c in goal) or len(set(goal)) != len(goal):
        return None  # each letter once, and every letter of the word on the board

    def done(state):
        return any(column[:len(goal)] == goal for column in state)

    start = tuple(tuple(column) for column in columns)
    previous = {start: None}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        if done(state):
            moves = []
            while previous[state] is not None:
                state, move = previous[state]
                moves.append(move)
            return moves[::-1]
        if len(previous) > MAX_STATES:
            raise RuntimeError(f"more than {MAX_STATES} boards searched: too many cubes for this search")
        for src, column in enumerate(state):
            if not column:
                continue
            for dest in sorted(range(len(state)), key=lambda d: abs(d - src)):
                target = state[dest]
                if dest == src or len(target) >= rows:
                    continue
                nxt = list(state)
                nxt[src] = column[:-1]
                nxt[dest] = target + column[-1:]
                nxt = tuple(nxt)
                if nxt not in previous:
                    previous[nxt] = (state, (src, dest))
                    queue.append(nxt)
    return None


def main():
    word = (sys.argv[1] if len(sys.argv) > 1 else "GUY").upper()
    rclpy.init()
    e = ex.make_experiment(ex.load_config())
    try:
        e._with_retry("adding the table and the riser to MoveIt", e._add_table)
        e._with_retry("moving the arm to observe", e._go_observe)
        e._observe_pose = e._with_retry("recording the observe pose", e._arm.ee_pose)
        e._with_retry("resetting the cubes", e._reset_cubes)  # the real arm: build the towers by hand, then Enter
    except RuntimeError as error:
        print(f"[start] giving up: {error}")
        return
    e._reset_board()
    e.show_board()
    columns = [tuple(c for c in column if c is not None) for column in e._db]
    try:
        moves = plan(columns, word, e._rows)
    except RuntimeError as error:
        print(f"no plan for {word}: {error}")
        return
    if moves is None:
        print(f"{word} cannot be built from the cubes on the board")
        return
    print(f"{word}: {len(moves)} moves: " + ", ".join(f"{s} {d}" for s, d in moves))
    if ex.read_line("Enter to start the demo (Esc to exit)> ") is None:
        return
    for i, (src, dest) in enumerate(moves, 1):
        print(f"move {i}/{len(moves)}: {src} {dest}")
        try:
            e.play(src, dest)
        except (RuntimeError, ValueError) as error:
            print(f"move failed: {error}. Demo stopped; the arm is back at observe.")
            return
        e.show_board()
    print(f"{word} is built in {len(moves)} moves.")


if __name__ == "__main__":
    main()

"""The demo's planner: the shortest sequence of pick and places that builds a word in one column (as in the game: the
last letter on the table, the first on top), by a breadth-first search over the board. No ROS. Used by the word_demo
experiment (experiments/word_demo), which plays the moves.
"""
from collections import deque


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

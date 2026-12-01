"""The board: where every cube is, as a pose (x, y, z, yaw) of its centre in base_link, and what follows from the poses:
the stacks and the block-world facts on(a, b), ontable(a), clear(a). No ROS.

A stack is the cubes whose centres are within half a cube of each other in x-y, bottom to top. In a stack, a cube is on
the one below it when it sits one level higher (size + gap, within LEVEL_TOLERANCE of a cube); the bottom cube is on the
table when it rests at level 0. Poses from vision (observe_cubes) may be a little off; the tolerances absorb that.

Starting poses (start_poses): the config's "towers" on the grid (yaw 0) and "placed" ({"xy": [x, y], "yaw": deg} on the
table, or {"on": id} on top of another cube, with its yaw).
"""
import math

import numpy as np

from gr_blocks_ros.cubes.cube import cube_ids

LEVEL_TOLERANCE = 0.25  # of a cube's size: how far off a level a cube may sit and still count as resting there


def start_poses(cfg, mode, geometry):
    """{id: (x, y, z, yaw)} of the cubes of `mode` at the start (cube.cube_ids order). Raises ValueError for a tower outside
    the grid, an unknown "on", a cycle or two cubes in the same place."""
    cube_ids(cfg, mode)  # raises on an id used twice
    poses = {}
    towers = sorted((int(c), t) for c, t in cfg["towers"][mode].items())
    if towers and not geometry.grid:
        raise ValueError(f"towers in {mode} need layout type grid")
    for column, tower in towers:
        if not 0 <= column < geometry.columns:
            raise ValueError(f"{mode} tower in column {column}: the grid has columns 0-{geometry.columns - 1}")
        if len(tower) > geometry.rows:
            raise ValueError(f"{mode} tower in column {column}: {len(tower)} cubes, the grid has {geometry.rows} rows")
        for row, cube_id in enumerate(tower):
            poses[cube_id] = (*geometry.cell(column, row), 0.0)
    placed = dict(cfg.get("placed", {}).get(mode, {}))
    while placed:
        progress = False
        for cube_id, spec in list(placed.items()):
            if not isinstance(spec, dict) or not (set(spec) <= {"xy", "yaw"} and "xy" in spec or set(spec) == {"on"}):
                raise ValueError(f"placed {cube_id}: expected {{\"xy\": [x, y], \"yaw\": deg}} or {{\"on\": id}}, got {spec!r}")
            if "xy" in spec:
                x, y = (float(v) for v in spec["xy"])
                poses[cube_id] = (x, y, geometry.level(0), math.radians(float(spec.get("yaw", 0.0))))
            elif spec["on"] in poses:
                x, y, z, yaw = poses[spec["on"]]
                poses[cube_id] = (x, y, z + geometry.cube_size + geometry.cube_gap, yaw)
            elif spec["on"] not in placed:
                raise ValueError(f"placed {cube_id}: on {spec['on']!r}, which is not a cube of {mode}")
            else:
                continue
            del placed[cube_id]
            progress = True
        if not progress:
            raise ValueError(f"placed: {sorted(placed)} stand on each other in a cycle")
    board = Board(geometry, poses)
    for stack in board.stacks():
        for below, above in zip(stack, stack[1:]):
            if poses[above][2] - poses[below][2] < geometry.cube_size * (1 - LEVEL_TOLERANCE):
                raise ValueError(f"cubes {below} and {above} are in the same place")
    return poses


class Board:
    """The cubes' poses: {id: (x, y, z, yaw)} in base_link. The derived queries are computed from the poses each time."""

    def __init__(self, geometry, poses):
        self.geometry = geometry
        self.size = geometry.cube_size
        self.poses = {i: tuple(float(v) for v in p) for i, p in poses.items()}

    def copy(self):
        return Board(self.geometry, self.poses)

    def move(self, cube_id, pose):
        """Set a cube's pose (x, y, z, yaw)."""
        self.poses[cube_id] = tuple(float(v) for v in pose)

    def xy(self, cube_id):
        return np.array(self.poses[cube_id][:2])

    # ---- stacks ----
    def stacks(self, exclude=()):
        """The stacks, each a list of ids bottom to top (ordered by the bottom cube's id); cubes in `exclude` left out."""
        stacks = []
        for cube_id in sorted(self.poses, key=lambda i: self.poses[i][2]):
            if cube_id in exclude:
                continue
            for stack in stacks:
                if np.linalg.norm(self.xy(stack[0]) - self.xy(cube_id)) < self.size / 2:
                    stack.append(cube_id)
                    break
            else:
                stacks.append([cube_id])
        return sorted(stacks, key=lambda s: s[0])

    def stack_of(self, cube_id):
        return next(s for s in self.stacks() if cube_id in s)

    def stack_at(self, xy, exclude=()):
        """The stack (ids bottom to top) whose cubes are within half a cube of `xy`, or [] if there is none."""
        for stack in self.stacks(exclude):
            if np.linalg.norm(self.xy(stack[0]) - np.asarray(xy, float)) < self.size / 2:
                return stack
        return []

    def top_z(self, stack):
        """z of the top of a stack (the table top for an empty one)."""
        return self.poses[stack[-1]][2] + self.size / 2 if stack else self.geometry.table_z

    def is_clear(self, cube_id):
        return self.stack_of(cube_id)[-1] == cube_id

    # ---- the block-world facts ----
    def _rests_on(self, z_above, z_below):
        return abs(z_above - z_below - (self.size + self.geometry.cube_gap)) <= LEVEL_TOLERANCE * self.size

    def facts(self):
        """{("on", a, b), ("ontable", a), ("clear", a)} as in the paper's block world (no hand facts)."""
        out = set()
        for stack in self.stacks():
            bottom = stack[0]
            if abs(self.poses[bottom][2] - self.geometry.level(0)) <= LEVEL_TOLERANCE * self.size:
                out.add(("ontable", bottom))
            for below, above in zip(stack, stack[1:]):
                if self._rests_on(self.poses[above][2], self.poses[below][2]):
                    out.add(("on", above, below))
            out.add(("clear", stack[-1]))
        return out

    # ---- the grid ----
    def column_at(self, xy):
        """The grid column whose x-y is within half a cube of `xy`, or None (also None without a grid)."""
        g = self.geometry
        for column in range(g.columns):
            if np.linalg.norm(np.array(g.column_xy(column)) - np.asarray(xy, float)[:2]) < self.size / 2:
                return column
        return None

    def column(self, column):
        """The ids in a grid column, bottom to top."""
        return self.stack_at(self.geometry.column_xy(column))

    def grid(self):
        """grid[column][row] = id or None (rows from the table up), as the old db; cubes off the grid are left out."""
        g = self.geometry
        out = [[None] * g.rows for _ in range(g.columns)]
        for column in range(g.columns):
            for row, cube_id in enumerate(self.column(column)[:g.rows]):
                out[column][row] = cube_id
        return out

    def off_grid(self):
        """The stacks that are not on a grid column."""
        return [s for s in self.stacks() if self.column_at(self.xy(s[0])) is None]

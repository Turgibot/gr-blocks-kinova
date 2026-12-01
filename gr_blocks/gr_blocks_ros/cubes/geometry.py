"""The table, the ramp (riser), the cubes' size and the grid layout, from the config (gr_blocks.json + the experiment's json):
one geometry for the sim and the real arm. No ROS, no Gazebo: used by the experiment (cube positions, MoveIt boxes), SimGrArm
(the base height in the world) and the launch (the generated Gazebo world, world.py).

Frames: base_link is at the centre of the bottom of the robot base; +x is the direction the arm reaches at Home, +y the
robot's left, +z up. The base stands on a ramp of ramp_height on the table, so the table top is at z = -ramp_height.
"arm.position" is base_link relative to the centre of the table top, so the table's centre is at -arm.position in base_link.
In the Gazebo world base_link is at x = y = 0, z = table thickness + ramp_height (the table stands on the ground).

A cube resting on the table has its centre size / 2 + gap above the table top; each cube on top of another is size + gap
higher (level()).

Grid layout ("layout": {"type": "grid", ...}): column c (0 .. columns - 1, left to right as the robot sees it) at
y = columns_y + column_spacing * ((columns - 1) / 2 - c), all at x = tower_x; row r (0 = on the table) at level r.
"""
TABLE_GAP = 0.002  # m, the MoveIt riser box sits this much lower: the base_link mesh bottom is exactly at z = 0


class Geometry:
    """The config's "table", "arm", "ramp", "cube" and "layout" (see gr_blocks.json)."""

    def __init__(self, cfg):
        self.table_size = tuple(float(v) for v in cfg["table"]["size"])  # (x, y) of the table top
        self.table_thickness = float(cfg["table"]["thickness"])
        self.arm_position = tuple(float(v) for v in cfg["arm"]["position"])  # base_link relative to the table's centre
        self.table_center = (-self.arm_position[0], -self.arm_position[1])  # (x, y) in base_link
        self.ramp_height = float(cfg["ramp"]["height"])
        self.ramp_footprint = tuple(float(v) for v in cfg["ramp"]["footprint"])
        self.cube_size = float(cfg["cube"]["size"])
        self.cube_gap = float(cfg["cube"]["gap"])
        self.table_z = -self.ramp_height  # the table top in base_link
        self.base_z_world = self.table_thickness + self.ramp_height  # base_link in the Gazebo world
        layout = cfg["layout"]
        self.grid = layout["type"] == "grid"
        if layout["type"] not in ("grid", "none"):
            raise ValueError(f"layout type {layout['type']!r}: expected 'grid' or 'none'")
        self.tower_x = float(layout["tower_x"])
        self.columns = int(layout["columns"]) if self.grid else 0
        self.columns_y = float(layout["columns_y"])
        self.column_spacing = float(layout["column_spacing"])
        self.rows = int(layout["rows"])

    def level(self, row):
        """z (base_link) of the centre of a cube resting `row` cubes above the table (0 = on the table)."""
        return self.table_z + self.cube_size / 2 + self.cube_gap + (self.cube_size + self.cube_gap) * row

    def column_xy(self, column):
        """(x, y) of a grid column in base_link."""
        return self.tower_x, self.columns_y + self.column_spacing * ((self.columns - 1) / 2 - column)

    def cell(self, column, row):
        """(x, y, z) of the centre of a cube at grid cell (column, row), in base_link."""
        return (*self.column_xy(column), self.level(row))

    def table_box(self):
        """(size, centre) of the table box in base_link."""
        return ((*self.table_size, self.table_thickness), (*self.table_center, self.table_z - self.table_thickness / 2))

    def ramp_box(self):
        """(size, centre) of the riser box in base_link (for MoveIt: TABLE_GAP lower than the real riser)."""
        return ((*self.ramp_footprint, self.ramp_height), (0.0, 0.0, -self.ramp_height / 2 - TABLE_GAP))


def towers(cfg, mode):
    """The starting towers of `mode` ("sim" or "real") from the config's "towers": ((column, (ids bottom to top)), ...).
    A tower is a string (one id per character) or a list of ids."""
    return tuple(sorted((int(column), tuple(ids)) for column, ids in cfg["towers"][mode].items()))

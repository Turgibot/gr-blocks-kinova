"""The table, the riser and the cube cells, from gr_blocks.json: one geometry for the sim and the real arm. No ROS, no Gazebo:
used by the experiment (cell positions, MoveIt boxes), SimGrArm (the base height in the world) and the launch (the generated
Gazebo world, world.py).

Frames: base_link is at the centre of the bottom of the robot base; +x is the direction the arm reaches at Home, +y the
robot's left, +z up. The base stands on a riser of ramp_height on the table, so the table top is at z = -ramp_height. In the
Gazebo world the table top is at z = TABLE_THICKNESS and base_link at TABLE_THICKNESS + ramp_height (x = y = 0).

Cells: column c (0 .. columns - 1, left to right as the robot sees it) at y = columns_y + COLUMN_SPACING * ((columns - 1) / 2 - c),
all at x = TOWER_X; row r (0 = on the table) with its centre FIRST_CUBE_Z + r * ROW_SPACING above the table top.
"""
ROWS = 9
TOWER_X = 0.85  # m; at x >= 0.9 the outer columns are out of reach at rows 0-1 (IK, 15 deg approach)
COLUMN_SPACING = 0.09  # m, cube 0.045 + gap 0.045
FIRST_CUBE_Z = 0.023  # m, centre of a cube on the table, above the table top (0.5 mm gap)
ROW_SPACING = 0.0455  # m, cube 0.045 + 0.5 mm gap
CUBE_SIZE = 0.045  # m
TABLE_THICKNESS = 0.30  # m, the table box (Gazebo and MoveIt); in the world it stands on the ground, top at z = 0.30
RAMP_FOOTPRINT = (0.17, 0.17)  # m, assumed (not measured): the base (0.092 m across) with a margin, within the table's back edge
TABLE_GAP = 0.002  # m, the MoveIt riser box sits this much lower: the base_link mesh bottom is exactly at z = 0


class Geometry:
    """The json's "ramp_height", "columns", "columns_y", "table_size" and "table_center" (see gr_blocks.json)."""

    def __init__(self, cfg):
        self.ramp_height = float(cfg["ramp_height"])
        self.columns = int(cfg["columns"])
        self.columns_y = float(cfg["columns_y"])
        self.table_size = tuple(float(v) for v in cfg["table_size"])  # (x, y) of the table top
        self.table_center = tuple(float(v) for v in cfg["table_center"])  # (x, y) in base_link
        self.table_z = -self.ramp_height  # the table top in base_link
        self.base_z_world = TABLE_THICKNESS + self.ramp_height  # base_link in the Gazebo world

    def cell(self, column, row):
        """(x, y, z) of the centre of a cube at (column, row), in base_link."""
        return (TOWER_X, self.columns_y + COLUMN_SPACING * ((self.columns - 1) / 2 - column),
                self.table_z + FIRST_CUBE_Z + ROW_SPACING * row)

    def table_box(self):
        """(size, centre) of the table box in base_link."""
        return ((*self.table_size, TABLE_THICKNESS), (*self.table_center, self.table_z - TABLE_THICKNESS / 2))

    def ramp_box(self):
        """(size, centre) of the riser box in base_link (for MoveIt: TABLE_GAP lower than the real riser)."""
        return ((*RAMP_FOOTPRINT, self.ramp_height), (0.0, 0.0, -self.ramp_height / 2 - TABLE_GAP))


def towers(cfg, mode):
    """The starting towers of `mode` ("sim" or "real") from the json's "towers": ((column, letters bottom to top), ...)."""
    return tuple(sorted((int(column), letters) for column, letters in cfg["towers"][mode].items()))

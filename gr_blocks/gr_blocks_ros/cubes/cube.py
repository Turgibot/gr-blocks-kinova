"""The cubes: each has an id (its name everywhere: the Gazebo model block_<id>, the weld topics, the board) and six faces,
each showing a symbol (text, or an image) or nothing. The size is the experiment's ("cube.size"; one size per experiment).
No ROS.

Faces, in the cube's own frame (yaw 0 = the cube's axes along base_link's): +x (away from the robot), -x (facing the
robot), +y (the robot's left), -y, +z (top), -z (bottom).

Config ("cubes" in gr_blocks.json, or an experiment's json):
    "cubes": {"A2": "A",                                     all six faces show "A"
              "S":  {"faces": {"all": "*", "+z": "B"},       "*" everywhere, "B" on top
                     "color": "yellow"},                     the body colour (default light wood, #f0deba)
              "P":  {"faces": {"-x": {"image": "p.png"}}}}   an image (relative to the experiment folder) on the front only
A face is a string (text, drawn in blue) or {"text": .., "color": ..} or {"image": ..}. A cube in the towers or placed
that "cubes" does not list shows its id on every face: "towers": {"sim": {"2": "RETH"}} are cubes R, E, T, H.
"""
import re
from dataclasses import dataclass, field

FACES = ("+x", "-x", "+y", "-y", "+z", "-z")
FRONT = "-x"  # the face towards the robot at yaw 0
ID_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")  # ids become Gazebo model and topic names
DEFAULT_COLOR = "#f0deba"  # the body: light wood (worlds/textures/*.png)
DEFAULT_TEXT_COLOR = "#284696"  # the symbols: blue


@dataclass(frozen=True)
class Face:
    """A symbol on a face: text (in `color`), or an image file; both None = a blank face."""
    text: str | None = None
    image: str | None = None
    color: str = DEFAULT_TEXT_COLOR

    @property
    def label(self):
        """What the face shows, as text: the text, the image file's name, or "" for a blank face."""
        if self.text is not None:
            return self.text
        return self.image.rsplit("/", 1)[-1] if self.image else ""


@dataclass
class Cube:
    id: str
    faces: dict = field(default_factory=dict)  # face (FACES) -> Face
    color: str = DEFAULT_COLOR

    def face(self, name=FRONT):
        return self.faces.get(name, Face())

    def label(self, face=FRONT):
        """What `face` shows (default: the front face)."""
        return self.face(face).label


def parse_face(value, where):
    if isinstance(value, str):
        return Face(text=value)
    if isinstance(value, dict) and set(value) <= {"text", "image", "color"} and ("text" in value) != ("image" in value):
        return Face(**value)
    raise ValueError(f"{where}: a face is text or {{\"text\": .., \"color\": ..}} or {{\"image\": ..}}, got {value!r}")


def parse_cube(cube_id, value):
    """A Cube from its config entry (see the module doc); value None = the id on every face."""
    if not ID_PATTERN.match(cube_id):
        raise ValueError(f"cube id {cube_id!r}: use letters, digits and _ only")
    if value is None:
        value = cube_id
    if isinstance(value, str):
        face = Face(text=value)
        return Cube(cube_id, {name: face for name in FACES})
    if not isinstance(value, dict) or not set(value) <= {"faces", "color"}:
        raise ValueError(f"cube {cube_id}: expected text or {{\"faces\": {{..}}, \"color\": ..}}, got {value!r}")
    faces_cfg = value.get("faces", {})
    unknown = set(faces_cfg) - set(FACES) - {"all"}
    if unknown:
        raise ValueError(f"cube {cube_id}: unknown faces {sorted(unknown)} (use all {' '.join(FACES)})")
    faces = {}
    if "all" in faces_cfg:
        face = parse_face(faces_cfg["all"], f"cube {cube_id} face all")
        faces = {name: face for name in FACES}
    for name in FACES:
        if name in faces_cfg:
            faces[name] = parse_face(faces_cfg[name], f"cube {cube_id} face {name}")
    return Cube(cube_id, faces, value.get("color", DEFAULT_COLOR))


def cube_ids(cfg, mode):
    """The ids of the cubes of `mode` ("sim" or "real"): the towers (by column, bottom to top), then "placed" (in its
    order). Raises ValueError on a repeated id."""
    ids = [i for _, tower in sorted((int(c), t) for c, t in cfg["towers"][mode].items()) for i in tower]
    ids += list(cfg.get("placed", {}).get(mode, {}))
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"cube ids used more than once in {mode}: {repeated} (two cubes with the same symbol need "
                         "different ids, e.g. \"cubes\": {\"A1\": \"A\", \"A2\": \"A\"})")
    return ids


def cubes(cfg, mode):
    """{id: Cube} of the cubes of `mode`, in cube_ids order."""
    table = cfg.get("cubes", {})
    return {i: parse_cube(i, table.get(i)) for i in cube_ids(cfg, mode)}

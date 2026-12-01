"""Unit tests of the cube faces in the world (no Gazebo): plate poses, textures. The orientation of the images was checked
by rendering (render_faces.py)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gr_blocks_ros.cubes.cube import FACES, parse_cube  # noqa: E402
from gr_blocks_ros.cubes.textures import face_textures  # noqa: E402
from gr_blocks_ros.cubes.world import PLATE_AXES, PLATE_T, cube_sdf, plate_pose  # noqa: E402


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


@pytest.mark.parametrize("face", FACES)
def test_plate_outside_its_face_facing_out(face):
    x, y, z, r, p, w = plate_pose(face, 0.045)
    n = np.array(PLATE_AXES[face][0], float)
    assert np.allclose([x, y, z], n * (0.0225 + PLATE_T / 2))
    assert np.allclose(rot(r, p, w)[:, 2], n)  # the plate's +z (its image side) points out


def test_textures(tmp_path):
    packaged = tmp_path / "pkg"
    packaged.mkdir()
    (packaged / "A.png").write_bytes(b"x")
    cubes = {"A": parse_cube("A", None), "A2": parse_cube("A2", {"faces": {"all": "A"}, "color": "red"}),
             "S": parse_cube("S", {"faces": {"+z": "*", "-x": {"image": "p.png"}}})}
    (tmp_path / "p.png").write_bytes(b"x")
    t = face_textures(cubes, str(tmp_path / "out"), str(packaged), str(tmp_path))
    assert t["A"] == {f: str(packaged / "A.png") for f in FACES}  # the packaged letter
    assert all(os.path.isfile(p) and p.startswith(str(tmp_path / "out")) for p in t["A2"].values())  # drawn: other colour
    assert set(t["S"]) == {"+z", "-x"} and t["S"]["-x"] == str(tmp_path / "p.png")
    with pytest.raises(ValueError, match="no image"):
        face_textures({"P": parse_cube("P", {"faces": {"-x": {"image": "none.png"}}})}, str(tmp_path / "o"), None, str(tmp_path))
    with pytest.raises(ValueError):
        face_textures({"P": parse_cube("P", {"color": "notacolour"})}, str(tmp_path / "o"))


def test_cube_sdf_yaw_and_faces():
    cube = parse_cube("S", {"faces": {"+z": "*"}})
    sdf = cube_sdf(cube, (0.7, 0.1, -0.05, 0.5), 0.045, {"+z": "/t.png"}, 0.38)
    assert "<pose>0.7000 0.1000 0.3300 0 0 0.500000</pose>" in sdf
    assert sdf.count("<visual") == 2 and 'name="face_pz"' in sdf and "/t.png" in sdf

"""Render one cube from its six sides in a headless Gazebo and save the images, to check the face images' orientation
(world.PLATE_AXES / UV_TURN). Each face shows its own name. Not a pytest test (needs Gazebo with rendering):

    python3 gr_blocks/test/render_faces.py OUT_DIR

Runs gz sim in its own GZ_PARTITION (no ROS). Writes OUT_DIR/view_<face>.png: the face as seen from outside, side
faces with the world's up at the image's top, the top face with +x at the image's top, the bottom face (seen from
below) with +x at the image's top. Each image should show its face's name upright and readable.
"""
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from gr_blocks_ros.cubes.cube import FACES, parse_cube  # noqa: E402
from gr_blocks_ros.cubes.textures import face_textures  # noqa: E402
from gr_blocks_ros.cubes.world import cube_sdf  # noqa: E402

SIZE = 0.045
D = 0.12  # camera distance from the cube's centre
Z = 0.5  # cube height
CAMERAS = {  # face -> camera position and rpy (a camera looks along its +x, its +z is the image's top)
    "-x": ((-D, 0, Z), (0, 0, 0)),
    "+x": ((D, 0, Z), (0, 0, math.pi)),
    "+y": ((0, D, Z), (0, 0, -math.pi / 2)),
    "-y": ((0, -D, Z), (0, 0, math.pi / 2)),
    "+z": ((0, 0, Z + D), (0, math.pi / 2, 0)),
    "-z": ((0, 0, Z - D), (0, -math.pi / 2, math.pi)),
}

WORLD = """<?xml version="1.0"?>
<sdf version="1.9"><world name="faces">
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <gravity>0 0 0</gravity>
  <scene><ambient>1 1 1 1</ambient><background>0.3 0.3 0.3 1</background></scene>
  <light type="directional" name="sun"><pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.3 0.2 -1</direction></light>
  <light type="directional" name="under"><pose>0 0 -10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>0.3 -0.2 1</direction></light>
{cube}
{cameras}
</world></sdf>
"""

CAMERA = """  <model name="cam_{tag}"><static>true</static><pose>{x} {y} {z} {r} {p} {w}</pose><link name="link">
    <sensor name="cam" type="camera"><topic>/faces/{tag}</topic><update_rate>5</update_rate><always_on>1</always_on>
      <camera><horizontal_fov>0.6</horizontal_fov><image><width>256</width><height>256</height></image>
        <clip><near>0.01</near><far>5</far></clip></camera></sensor></link></model>
"""


def tag(face):
    return face.replace("+", "p").replace("-", "m")


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    cube = parse_cube("F", {"faces": {f: f.upper() for f in FACES}})
    textures = face_textures({"F": cube}, os.path.join(out, "textures"))
    model = cube_sdf(cube, (0, 0, Z, 0.0), SIZE, textures["F"], 0.0).replace('<model name="block_F">',
                                                                               '<model name="block_F"><static>true</static>')
    cams = "".join(CAMERA.format(tag=tag(f), x=p[0], y=p[1], z=p[2], r=r[0], p=r[1], w=r[2]) for f, (p, r) in CAMERAS.items())
    world = os.path.join(out, "faces.sdf")
    with open(world, "w") as f:
        f.write(WORLD.format(cube=model, cameras=cams))

    env = dict(os.environ, GZ_PARTITION=f"gr_render_faces_{os.getpid()}", GZ_IP="127.0.0.1")
    os.environ.update(env)
    sim = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", world], env=env,
                           stdout=open(os.path.join(out, "gz.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        from gz.msgs10.image_pb2 import Image as GzImage
        from gz.transport13 import Node
        from PIL import Image
        node = Node()
        got = {}

        def keep(face):
            def cb(msg):
                got[face] = msg
            return cb

        for face in CAMERAS:
            node.subscribe(GzImage, f"/faces/{tag(face)}", keep(face))
        deadline = time.time() + 60
        while len(got) < len(CAMERAS) and time.time() < deadline:
            time.sleep(0.5)
        for face, msg in got.items():
            Image.frombytes("RGB", (msg.width, msg.height), msg.data).save(os.path.join(out, f"view_{tag(face)}.png"))
        print("rendered:", sorted(got), "missing:", sorted(set(CAMERAS) - set(got)))
    finally:
        os.killpg(sim.pid, 15)
        sim.wait(10)


if __name__ == "__main__":
    main()

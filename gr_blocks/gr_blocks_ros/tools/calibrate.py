"""Manual calibration of the cube cells (gr_blocks.launch.py running):

    python3 -m gr_blocks_ros.tools.calibrate [--config RESOLVED.json] [--experiment DIR] [--json PATH] [key=value ...]

Asks for a cell "COLUMN ROW" (0 0 = the table cell at the far left). The arm reaches it the way the experiment reaches a
cube there (the base Experiment: same approach, tilted for low cells, gripper open), then takes jog commands:
x+ x- y+ y- z+ z-  move the end effector JOG_MM along that base_link axis (keeping its orientation); with a number
                   after it (x- 15) that many mm instead, JOG_MIN_MM to JOG_MAX_MM,
done               record the cell's offset, back out along the approach and return to observe.
q (or Esc) at the cell prompt prints the results and writes them under "calibration":
{"COLUMN ROW": {"offset_mm": [dx, dy, dz], "center": [x, y, z]}}, the cube centre (m, base_link) the arm should aim at,
merged with the cells the config has already. They go into --json, else the experiment's experiment.json (made if
missing), else the installed gr_blocks.json. Nothing in the experiment reads them yet.
"""
import argparse
import json
import os
import re

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory

from gr_blocks_ros.experiments import experiment as entry
from gr_blocks_ros.experiments.experiment_base import Experiment, read_line

JOG_MM = 2.0  # default step
JOG_MIN_MM, JOG_MAX_MM = 1.0, 50.0  # allowed range of a step typed after the axis
AXES = {"x": 0, "y": 1, "z": 2}


def installed_json():
    return os.path.join(get_package_share_directory("gr_blocks_ros"), "config", "gr_blocks.json")


def write_calibration(path, cells, known=None):
    """Merge `cells` into the "calibration" key of the json at `path` (made if missing), keeping the file's layout (one
    line per key). known: cells the config had already (e.g. from the parent json), kept unless re-calibrated."""
    if not os.path.isfile(path):
        with open(path, "w") as f:
            f.write("{}\n")
    with open(path) as f:
        text = f.read()
    merged = dict(known or {})
    merged.update(json.loads(text).get("calibration", {}))
    merged.update(cells)
    merged = dict(sorted(merged.items(), key=lambda kv: tuple(int(v) for v in kv[0].split())))
    line = '"calibration": ' + json.dumps(merged)
    if re.search(r'^\s*"calibration":', text, flags=re.M):
        text = re.sub(r'^(\s*)"calibration":.*?(,?)$', lambda m: m.group(1) + line + m.group(2), text, count=1, flags=re.M)
    else:
        end = text.rstrip().rfind("}")
        body = text[:end].rstrip()
        text = (body + (",\n\n  " if json.loads(text) else "\n  ") + line + ',\n  "_calibration": "cube centres set by hand with gr_blocks_ros.tools.calibrate: '
                '\\"COLUMN ROW\\" -> offset_mm (from the code\'s cell centre, base_link x y z) and center (m)"\n}\n')
    json.loads(text)  # still valid
    with open(path, "w") as f:
        f.write(text)


def print_results(cells):
    if not cells:
        print("no cells calibrated")
        return
    print("cell   offset (mm) x y z        centre (m) x y z")
    for key, c in cells.items():
        print(f"{key:5s}  {c['offset_mm'][0]:+6.1f} {c['offset_mm'][1]:+6.1f} {c['offset_mm'][2]:+6.1f}    "
              f"{c['center'][0]:.4f} {c['center'][1]:.4f} {c['center'][2]:.4f}")


def ask_cell(e):
    """(column, row) or None to quit."""
    g = e.geometry
    while True:
        line = read_line("cell (COLUMN ROW, e.g. 0 0) or q to quit> ")
        if line is None or line.strip().lower() in ("q", "quit"):
            return None
        parts = line.split()
        try:
            column, row = int(parts[0]), int(parts[1])
            if len(parts) == 2 and 0 <= column < g.columns and 0 <= row < g.rows:
                return column, row
        except (IndexError, ValueError):
            pass
        print(f"expected: column 0-{g.columns - 1} and row 0-{g.rows - 1}, e.g. 0 0")


def parse_jog(line):
    """'x+', 'x- 15' -> (axis index, signed step in m); None if the line is not a jog command (raises ValueError with the
    reason if the number is out of range or not a number)."""
    parts = line.split()
    if not parts or len(parts) > 2 or len(parts[0]) != 2 or parts[0][0] not in AXES or parts[0][1] not in "+-":
        return None
    mm = JOG_MM
    if len(parts) == 2:
        try:
            mm = float(parts[1])
        except ValueError:
            raise ValueError(f"{parts[1]!r} is not a number") from None
        if not JOG_MIN_MM <= mm <= JOG_MAX_MM:
            raise ValueError(f"the step must be {JOG_MIN_MM:.0f} to {JOG_MAX_MM:.0f} mm, got {parts[1]}")
    return AXES[parts[0][0]], (mm if parts[0][1] == "+" else -mm) / 1000


def calibrate_cell(e, column, row):
    """Reach the cell, jog until done; returns (the cell centre, the offset) (m, base_link). Raises RuntimeError if a
    move fails."""
    cube = np.array(e.geometry.cell(column, row))
    approach = e._approach(e._tilted(cube[2]))
    aim = e._grip_offset(approach)
    position = e._reach(cube, approach)
    offset = np.zeros(3)
    while True:
        line = read_line(f"x+ x- y+ y- z+ z- [mm, default {JOG_MM:.0f}] done> ")
        command = "done" if line is None else line.strip().lower()
        if command == "done":
            break
        try:
            jog = parse_jog(command)
        except ValueError as error:
            print(error)
            continue
        if jog is None:
            print(f"expected: x+ x- y+ y- z+ z-, optionally with mm ({JOG_MIN_MM:.0f}-{JOG_MAX_MM:.0f}, e.g. x- 15), or done")
            continue
        step = np.zeros(3)
        step[jog[0]] = jog[1]
        try:
            e._straight(position + offset + step, cube + aim + offset + step, duration=e.MIN_MOVE_DURATION)
            offset += step
        except RuntimeError as error:
            print(f"jog failed: {error}")
        print(f"offset (mm): x {offset[0] * 1000:+.1f}  y {offset[1] * 1000:+.1f}  z {offset[2] * 1000:+.1f}")
    retreat = -e.RETREAT_M * approach  # back out the way the gripper came in, then to observe
    e._straight(position + offset + retreat, cube + aim + offset + retreat, duration=e.RETREAT_DURATION)
    e._return_to_observe()
    return cube, offset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", default=None, help="the json to write the results into (default: the experiment's "
                        "experiment.json, else the installed gr_blocks.json)")
    args, rest = parser.parse_known_args()
    cfg, experiment_dir = entry.load(rest)
    path = args.json or (os.path.join(experiment_dir, "experiment.json") if experiment_dir else installed_json())

    rclpy.init()
    from gr_blocks_ros.arm.gr_arm import make_arm
    e = Experiment(cfg, make_arm(cfg), experiment_dir)  # the base class: the cells, not the experiment's game
    try:
        e.setup(scene_cubes=False)  # the cubes on the table need not be where the config puts them
    except RuntimeError as error:
        print(f"[start] giving up: {error}")
        return
    cells = {}
    while True:
        cell = ask_cell(e)
        if cell is None:
            break
        try:
            cube, offset = calibrate_cell(e, *cell)
        except RuntimeError as error:
            print(f"cell {cell[0]} {cell[1]} failed: {error}; back to observe")
            try:
                e._return_to_observe()
            except RuntimeError as error2:
                print(f"could not return to observe: {error2}")
            continue
        key = f"{cell[0]} {cell[1]}"
        cells[key] = {"offset_mm": [round(v * 1000, 1) for v in offset],
                      "center": [round(float(v), 4) for v in cube + offset]}
        print(f"cell {key}: offset (mm) {cells[key]['offset_mm']}, centre (m) {cells[key]['center']}")
    print_results(cells)
    if cells:
        write_calibration(path, cells, cfg.get("calibration", {}))
        print(f"written to {path} (\"calibration\")")


if __name__ == "__main__":
    main()

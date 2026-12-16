"""The table, then the Kinect, in one run (gr_blocks.launch.py and the Kinect node running, mode real):

    python3 -m gr_blocks_ros.tools.calibrate_all --config RESOLVED.json

  1. the table: table_calibrate --edges (the fingertip, the top, the two edge marks, the plus; you jog and type touch),
  2. RESOLVED.json is written again with the new table (the same parent, experiment and overrides as before), so the
     next tools put the table where it now is,
  3. the Kinect: you place the cubes at kinect_calibrate's LAYOUT (printed) and press Enter (s = skip: the Kinect has not
     moved relative to the arm, its calibration still holds); kinect_calibrate --write. The arm waits at observe.
     If it fails (a cube missing, the stack not built), you fix the cubes and press Enter to read again (q = quit).
A step that fails stops the run; what it wrote before stays.
"""
import argparse
import json
import sys


def resolve_again(path):
    """Write the resolved config at `path` again (the new calibration merged), from the sources it records."""
    from gr_blocks_ros import config
    with open(path) as f:
        old = json.load(f)[config.RESOLVED]
    cfg = config.resolve(old.get("experiment"), old.get("overrides", []), old.get("parent"))
    return config.write(cfg, path)


def run_tool(module, argv):
    """module.main() with sys.argv = argv (the tools parse sys.argv)."""
    saved = sys.argv
    sys.argv = argv
    try:
        return module.main()
    finally:
        sys.argv = saved


def main():
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate, table_calibrate
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="the resolved config (it is written again after the table)")
    args = parser.parse_args()

    print("=== 1/3 the table")
    before, _ = table_calibrate.newest_table_record()
    run_tool(table_calibrate, ["table_calibrate", "--config", args.config, "--edges", "--plate-mm", "0"])
    after, _ = table_calibrate.newest_table_record()
    if after == before:
        print("no new table calibration: stopping (the Kinect is not calibrated against the old table)")
        return

    print("\n=== 2/3 the resolved config")
    print(f"written again: {resolve_again(args.config)}")

    print("\n=== 3/3 the Kinect")
    print("place the cubes (centre, mm from C; edges parallel to the table's), keep hands out of the camera's view:")
    for i, (along, across, count) in enumerate(kinect_calibrate.LAYOUT):
        print(f"  {i + 1}: {along * 1000:.0f} mm along, {across * 1000:.0f} mm across" +
              (f", a stack of {count}" if count > 1 else ""))
    prompt = "Enter = calibrate the Kinect, s = skip (the Kinect has not moved relative to the arm)> "
    while True:
        line = read_line(prompt)
        if line is None or line.strip().lower() in ("s", "q"):
            print("the Kinect: skipped (its calibration is kept)")
            return
        if run_tool(kinect_calibrate, ["kinect_calibrate", "--write"]):
            return
        # e.g. the stack of 2 forgotten (2026-12-15): fix the cubes and read again, the table stays done
        prompt = "fix the cubes (see the stacks above), then Enter = try again, q = quit> "


if __name__ == "__main__":
    main()

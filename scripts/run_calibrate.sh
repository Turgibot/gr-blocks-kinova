#!/bin/bash
# Manual calibration of the cube cells on the real Gen3 (gr_blocks_ros.tools.calibrate):
#   scripts/run_calibrate.sh [EXPERIMENT] [key=value ...]
# Without EXPERIMENT the cells are those of gr_blocks.json and the results go into it ("calibration"); with one, its
# grid and its experiment.json. Real mode on the real hardware (MoveIt on, RViz off). Esc / q (or Ctrl+C) stops.
source "$(dirname "$0")/run_common.sh"

parse_args "" "$@"
build_and_source
resolve_config calibrate mode='"real"' use_fake_hardware=false moveit=true rviz=false
start_launch
echo
echo "THE ARM WILL MOVE: on start it moves to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start the calibration (Ctrl+C to stop) " || exit 1
if [ -n "$EXP_DIR" ]; then
    python3 -m gr_blocks_ros.tools.calibrate --config "$CONFIG"
else
    python3 -m gr_blocks_ros.tools.calibrate --config "$CONFIG" --json "$JSON"
fi

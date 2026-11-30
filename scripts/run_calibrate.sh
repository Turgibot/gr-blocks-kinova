#!/bin/bash
# Manual calibration of the cube cells on the real Gen3 (gr_blocks_ros.calibrate): sets gr_blocks.json to real mode on
# the real hardware (MoveIt on, RViz off), rebuilds, starts the launch in the background, then runs the calibration in
# this terminal. The results go into the source gr_blocks.json ("calibration"). Esc / q (or Ctrl+C) stops everything.
source "$(dirname "$0")/run_common.sh"

set_json mode='"real"' use_fake_hardware=false moveit=true rviz=false || exit 1
build_and_source
start_launch calibrate
echo
echo "THE ARM WILL MOVE: on start it moves to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start the calibration (Ctrl+C to stop) " || exit 1
python3 -m gr_blocks_ros.calibrate --json "$JSON"

#!/bin/bash
# An experiment on the real Gen3:  scripts/run_real.sh [EXPERIMENT] [key=value ...]
#   EXPERIMENT  a folder, or a name under gr_blocks/gr_blocks_ros/experiments/ (default word_game)
#   key=value   config values for this run only
# The run's config: gr_blocks.json + the experiment's json + mode real on the real hardware, MoveIt on, RViz off + yours.
# Rebuilds, starts gr_blocks.launch.py in the background (Kortex driver, controllers, move_group) and runs the
# experiment in this terminal. Esc (or Ctrl+C) stops everything. The robot's IP and gripper settings are the config's.
source "$(dirname "$0")/run_common.sh"

parse_args word_game "$@"
build_and_source
resolve_config real mode='"real"' use_fake_hardware=false moveit=true rviz=false
start_launch
echo
echo "THE ARM WILL MOVE: on start the experiment moves it to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start the experiment (Ctrl+C to stop) " || exit 1
run_experiment

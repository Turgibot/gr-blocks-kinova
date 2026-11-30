#!/bin/bash
# The experiment on the real Gen3: sets gr_blocks.json to real mode on the real hardware (MoveIt on, RViz off), rebuilds,
# starts gr_blocks.launch.py in the background (Kortex driver, controllers, move_group) and runs the experiment in this
# terminal. Esc (or Ctrl+C) stops everything. The robot's IP and gripper settings are the ones in gr_blocks.json.
source "$(dirname "$0")/run_common.sh"

set_json mode='"real"' use_fake_hardware=false moveit=true rviz=false || exit 1
build_and_source
start_launch real
echo
echo "THE ARM WILL MOVE: on start the experiment moves it to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start the experiment (Ctrl+C to stop) " || exit 1
run_experiment

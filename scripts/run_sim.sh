#!/bin/bash
# The experiment in Gazebo: sets gr_blocks.json to sim mode (MoveIt on, RViz off, Gazebo window on), rebuilds, starts
# gr_blocks.launch.py in the background and runs the experiment in this terminal. Esc (or Ctrl+C) stops everything.
source "$(dirname "$0")/run_common.sh"

set_json mode='"sim"' moveit=true rviz=false gui=true || exit 1
build_and_source
export GZ_IP=${GZ_IP:-127.0.0.1}
start_launch sim
run_experiment

#!/bin/bash
# An experiment in Gazebo:  scripts/run_sim.sh [EXPERIMENT] [key=value ...]
#   EXPERIMENT  a folder, or a name under gr_blocks/gr_blocks_ros/experiments/ (default word_game)
#   key=value   config values for this run only (e.g. gui=false, free_play=false, towers.sim.2=HER)
# The run's config: gr_blocks.json + the experiment's json + mode sim, MoveIt on, RViz off, Gazebo window on + yours.
# Rebuilds, starts gr_blocks.launch.py in the background and runs the experiment in this terminal. Esc (or Ctrl+C)
# stops everything.
source "$(dirname "$0")/run_common.sh"

parse_args word_game "$@"
build_and_source
resolve_config sim mode='"sim"' moveit=true rviz=false gui=true
export GZ_IP=${GZ_IP:-127.0.0.1}
start_launch
run_experiment

#!/bin/bash
# Demo on the real Gen3: the arm builds a word by itself (gr_blocks_ros.demo; default GUY). Usage: run_demo.sh [WORD]
# Sets gr_blocks.json to real mode on the real hardware (MoveIt on, RViz off), rebuilds, starts the launch in the
# background, then runs the demo in this terminal. Esc (or Ctrl+C) stops everything.
source "$(dirname "$0")/run_common.sh"

set_json mode='"real"' use_fake_hardware=false moveit=true rviz=false || exit 1
build_and_source
start_launch demo
echo
echo "THE ARM WILL MOVE: on start it moves to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start (Ctrl+C to stop) " || exit 1
python3 -m gr_blocks_ros.demo "${1:-GUY}"

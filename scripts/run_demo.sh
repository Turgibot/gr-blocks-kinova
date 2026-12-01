#!/bin/bash
# Demo on the real Gen3: the arm builds a word by itself (gr_blocks/gr_blocks_ros/experiments/word_demo).
#   scripts/run_demo.sh [WORD] [key=value ...]     (default GUY)
# The same as scripts/run_real.sh word_demo custom.word=WORD. Esc (or Ctrl+C) stops everything.
source "$(dirname "$0")/run_common.sh"

WORD=${1:-GUY}
[ $# -gt 0 ] && shift
parse_args word_demo "$@"
build_and_source
resolve_config demo mode='"real"' use_fake_hardware=false moveit=true rviz=false "custom.word=\"$WORD\""
start_launch
echo
echo "THE ARM WILL MOVE: on start it moves to the observe pose."
echo "E-stop in reach, nobody in the workspace."
read -r -p "Press Enter to start (Ctrl+C to stop) " || exit 1
run_experiment

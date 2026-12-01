#!/bin/bash
# Create a new experiment:  scripts/new_experiment.sh [NAME]
# Asks for the name if it is not given (spaces become _), then creates gr_blocks/gr_blocks_ros/experiments/<NAME>/ with
# quick-start files: experiment.py (a subclass of Experiment with every hook), experiment.json (only a goal) and
# README.md. No ROS needed; nothing else is changed. Then: scripts/run_sim.sh NAME
REPO=$(cd "$(dirname "$0")/.." && pwd)
exec python3 "$REPO/gr_blocks/gr_blocks_ros/tools/new_experiment.py" "$@"

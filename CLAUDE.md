# CLAUDE.md

Guidance for Claude Code in this repo. Read `docs/PLAN.md` (the plan) first; `docs/REAL_ARM.md` for the real arm,
`gr_blocks/gr_blocks_ros/experiments/README.md` for experiments.

## What this is

A physical/simulated implementation of the experiment in Freedman & Zilberstein, *Integration of Planning with
Recognition for Responsive Interaction Using Classical Planners* (AAAI-17; PDF in `reference/`, gitignored), on a
**Kinova Gen3 7-DoF arm with a Robotiq 2F-140 gripper**, in Gazebo (first) and on the real arm (later).

- The Gen3 plays **R_ing** (the recognizing, helping robot). A **human plays R_ed** and builds a word from lettered blocks.
- The symbolic side (recognition, plans) already exists in a sibling repo: `/home/guy/Projects/PhD/GR-Blocks`
  (GitHub `Turgibot/GR-Blocks`). This repo is only the robot side + glue. Do not re-derive the maths; reuse its outputs.
- First milestone: Gazebo, goal word **MASTER**, replaying the cached plans.

## User preferences (carried over from earlier sessions; the user's memory is keyed to other folders, so it is repeated here)

- Small verified steps. Show formulas, plans and costs. Do not add unrequested features.
- **Additive changes.** New files, not edits to existing ones. Ask before editing any existing file.
  Never edit `install.sh` or vendored code in `~/kinova-dev/ros_ws/src/ros2_*`.
- **Commit, push, merge and open PRs only when the user asks.** The remote is `origin` on GitHub (see Conventions).
- Separate feature branches from `main`, reviewable, with a "no regression" check where it applies.
- Report outcomes faithfully; if something is not verified, say so.
- **Never test on `ROS_DOMAIN_ID` 78**: it drives the real arm (and it is the scripts' default). Tests use another
  domain, checked empty first, and their own `GZ_PARTITION`.

## Conventions

- ROS 2 Jazzy, Ubuntu 24.04, Python. Package name `gr_blocks_ros` (ament_python), placed at the repo root as
  `gr_blocks/` (the ROS package folder; the Python module is `gr_blocks/gr_blocks_ros/`).
- This repo is cloned at `~/kinova-dev/ros_ws/src/gr-blocks-kinova` and built with kinova-dev's single workspace
  (`cd ~/kinova-dev/ros_ws && colcon build --packages-select gr_blocks_ros`). It is hidden from kinova-dev's git via
  `kinova-dev/.git/info/exclude`. Remote `origin`: `https://github.com/Turgibot/gr-blocks-kinova.git` (`main` pushed).
- `gr_blocks_ros` layout: `config.py` (the layered json), `arm/` (GrArm parent, SimGrArm, RealGrArm, gripper, relay),
  `cubes/` (cube, board, geometry, world, textures), `experiments/` (the Experiment base class, loader, entry point,
  and one folder per experiment, not installed), `tools/` (calibrate, new_experiment). New experiment:
  `scripts/new_experiment.sh`; run one with `scripts/run_sim.sh NAME` / `run_real.sh NAME`.
- Block-world facts are `on(x,y)`, `ontable(x)`, `clear(x)`, `holding(x)`, `handempty`; goal = "X on Y" pairs plus
  "last letter on the table".

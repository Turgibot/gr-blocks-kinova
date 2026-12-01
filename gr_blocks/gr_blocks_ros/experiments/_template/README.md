# _template

Copy this folder to start an experiment: `cp -r gr_blocks/gr_blocks_ros/experiments/_template gr_blocks/gr_blocks_ros/experiments/my_experiment`, then edit its
`experiment.json` (only the values you change) and `experiment.py` (only the hooks you change). Run it with
`scripts/run_sim.sh my_experiment` (or `run_real.sh`).

As it is, it is a working example: a 1.0 x 0.8 m table with the arm at (-0.40, 0.10) from its centre, 40 mm cubes
with symbols (1, 2, ★ with an S on top, ♥, an arrow on front and back), two on the grid and three off it, turned 25 and
-40 deg. The run ends when cube `one` is on cube `two` (`custom.goal`).

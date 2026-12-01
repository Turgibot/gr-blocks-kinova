# word_demo

The arm builds a word by itself (default GUY, `custom.word`): the cubes are reset to the starting towers (by hand on the
real arm), then the shortest sequence of pick and places that builds the word in one column (as in the game: the last
letter on the table, the first on top) is found by a breadth-first search (`gr_blocks_ros.experiments.demo_planner.plan`) and played move by
move. A failed move stops the demo (the arm is back at observe).

- `experiment.py`: `WordDemo(Experiment)`: `choose_goal` (reset, plan, confirm), `next_move` (the plan), `on_move`,
  `is_done`, `on_finish`.
- `experiment.json`: `custom.word`.

Run: `scripts/run_demo.sh GUY` (real arm), or `scripts/run_sim.sh word_demo custom.word=GUY` (needs the letters among
the sim's cubes, e.g. `custom.word=HER`).

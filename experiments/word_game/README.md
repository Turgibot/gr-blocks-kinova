# word_game

The game of the paper's block world, as it was before the experiment refactor: pick a word of the vocabulary
(`data/blockworld.json`), then type the moves until one column spells it (the last letter on the table, the first on
top). Score: 10 for the minimal number of moves, one point less per extra move.

- `experiment.py`: `WordGame(Experiment)`: `choose_goal` (the word), `is_done` (a column spells it), `on_move`,
  `on_finish` (the score).
- `experiment.json`: no overrides: everything comes from `gr_blocks/config/gr_blocks.json` (the sim's towers RETH, OMSL,
  ABWF; the real arm's WG, UY). `free_play` there (default true) plays without a word.

Run: `scripts/run_sim.sh word_game free_play=false` or `scripts/run_real.sh word_game`.

# Learning the opponent's cost online (Yedil)

`GamePlayer` (`mpc/game_theoretic.py`) predicts the other drone by solving the other
drone's MPC problem, with **one fixed guess** of its cost weights (and, for the pursuer,
a guess of the evader's goal from its heading). If the guess is wrong, nothing corrects it.

`EstimatingGamePlayer` (`mpc/estimating_game.py`) keeps **several candidate opponent
models** instead:

1. every step, each candidate predicts the opponent's path (the same best-response
   solve as `GamePlayer`, one `ThrustPlanner` per candidate);
2. each candidate is scored by how well the position it predicted 0.5 s ago (`lag=5`
   steps) matches where the opponent actually is, with old errors forgotten by a
   factor 0.8 per step;
3. the drone plans against the best-scoring candidate's prediction.

It uses only the opponent's **present state**, never its plan (`vedant_notes.md`,
rule 1), and the four-thrust model (rule 2). With a single candidate it is exactly
`GamePlayer` (checked in `tests/test_estimating_game.py`).

Default candidates:

| Player | Candidate opponent models |
|---|---|
| pursuer (models the evader) | evasion weight 0.2 / 0.8 / 3.2 x goal pull 3 / 10, goal guessed from heading |
| evader (models the pursuer) | pursuit weight 0.3 / 1 / 3 x terminal weight 5 / 20 |

Custom candidates: `EstimatingGamePlayer(..., candidates=[Candidate(weights, goal), ...])`.
Cost: one extra IPOPT solve per candidate per step (6 candidates is about 3-5x slower than `GamePlayer`).

## Run it

```sh
python -m drone_control.pursuit --evader game --pursuer game-est --view   # estimating pursuer
python -m drone_control.pursuit --evader game-est --pursuer game --view   # estimating evader
python -m unittest tests.test_estimating_game
```

## Study: `estimator_study.py`

```sh
python -m mpc.yedil.estimator_study            # 360 games, ~1.5 h on 12 workers -> out_estimator_study.csv
python -m mpc.yedil.estimator_study --report   # tables from the CSV
```

The project's pursuit world (`drone_control/pursuit.py`), MuJoCo Skydio X2, depth-sensor
observation of the evader on, evader 2 m/s, pursuer 3 m/s, 22 s per game. Each cell is
8 games: 4 evader goals x 2 sensor-noise seeds. Information levels of the tested drone:

- **nominal**: `GamePlayer` as it is (one fixed guess)
- **oracle**: knows the opponent's true weights (and a pursuer the evader's true goal)
- **estimator**: `EstimatingGamePlayer` with the default candidates

The opponent plays its true cost with the nominal guess about the tested drone.
Cells are captured / reached goal / timeout.

**Side A, the pursuer is tested** (columns: the real evader; cautious = evasion 3.2,
reckless = 0.2, eager = goal pull 10)

| pursuer | default | cautious | reckless | eager | all 32 |
|---|---|---|---|---|---|
| nominal | 3/0/5 | 3/0/5 | 2/0/6 | 2/1/5 | 10/1/21 |
| oracle | 0/0/8 | 0/0/8 | 1/0/7 | 1/0/7 | 2/0/30 |
| estimator | 3/0/5 | 4/1/3 | 1/3/4 | 4/1/3 | 12/5/15 |
| picked the true model | 18% | 27% | 30% | 4% | |

**Side B, the evader is tested** (columns: the real pursuer; gentle = pursuit 0.3 /
terminal 5, aggressive = pursuit 3)

| evader | default | gentle | aggressive | all 24 |
|---|---|---|---|---|
| nominal | 3/0/5 | 1/3/4 | 8/0/0 | 12/3/9 |
| oracle | 3/0/5 | 0/2/6 | 7/0/1 | 10/2/12 |
| estimator | 3/1/4 | 0/3/5 | 6/0/2 | 9/4/11 |
| picked the true model | 6% | 43% | 13% | |

**Side C, both drones at the same level** (all 4 evader x 3 pursuer types, 96 games each):
both nominal 39/18/39, both estimator 46/18/32. Picked the true model: pursuer 22%, evader 24%.

No solver failures in any of the 360 games.

### What it shows (and does not)

- **The estimator does not clearly beat `GamePlayer` here.** The estimating pursuer
  captures a little more (12 vs 10 of 32) but also lets the evader reach its goal more
  often (5 vs 1); the estimating evader is captured a little less (9 vs 12 of 24).
  Both-estimator games end in capture more often (46 vs 39 of 96). With 8 games per
  cell, differences of a few games are within noise.
- **It rarely identifies the "true" model** (4-43% of steps). Several candidates
  predict almost the same short-term motion, and the score rewards prediction
  accuracy, not the right label.
- **Knowing the evader's true cost and goal made the pursuer worse** (oracle: 2
  captures, 30 timeouts). Not investigated yet. A likely cause: the pursuer then
  predicts the evader flying straight to its goal, while the real evader also dodges
  (its 1/d^2 term and radius constraint), so planning against the "correct" model
  leaves it a step behind. This is worth checking before drawing conclusions.
- 22 s is short for this geometry: most games time out at every information level.

The same idea was tested more extensively on a separate 12-state SLSQP implementation
(900 games: pursuer, evader and both estimating, vs an oracle): there the estimator
matched the oracle when one side estimated and cost about 5% of captures (2% of target
denials) when both did.

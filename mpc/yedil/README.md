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

### Level of reasoning (`level=1` or `level=2`)

To predict the opponent, the drone imagines the opponent planning. The question is what
that imagined opponent is reacting to:

- **level 1** (default, as in `GamePlayer`): to this drone's *actual* last plan;
- **level 2**: to what the *opponent expects* this drone to do. The drone first plans
  itself as the opponent would imagine it (the role's default `GamePlayer` weights; an
  evader's goal guessed from its heading), then predicts the opponent's response to
  that. One extra IPOPT solve per step.

Why it matters: the opponent cannot see this drone's plan, so it acts on its *belief*
about this drone. Level 1 ignores that. A pursuer that knew the evader's true cost and
goal but reasoned at level 1 predicted the evader flying past it toward the goal, so it
waited about 0.9 m in front of the evader, on the evader-goal line. The real evader
expected to be charged and backed off, so they drifted until time ran out (0 captures
in 8 games for the default evader). At level 2 the same pursuer captured 5 of 8.
Cost: one extra IPOPT solve per candidate per step (6 candidates is about 3-5x slower than `GamePlayer`).

## Run it

```sh
python -m drone_control.pursuit --evader game --pursuer game-est2 --view   # estimating pursuer, level 2
python -m drone_control.pursuit --evader game-est2 --pursuer game --view   # estimating evader, level 2
python -m drone_control.pursuit --evader game --pursuer game-est --view    # level 1
python -m unittest tests.test_estimating_game
```

## Study: `estimator_study.py`

```sh
python -m mpc.yedil.estimator_study            # 568 games, ~2.5 h on 12 workers -> out_estimator_study.csv
python -m mpc.yedil.estimator_study --report   # tables from the CSV (finished games are skipped on rerun)
```

The project's pursuit world (`drone_control/pursuit.py`), MuJoCo Skydio X2, depth-sensor
observation of the evader on, evader 2 m/s, pursuer 3 m/s, 22 s per game. Each cell is
8 games: 4 evader goals x 2 sensor-noise seeds. Information levels of the tested drone:

- **nominal**: `GamePlayer` as it is (one fixed guess, level 1)
- **oracle**: knows the opponent's true weights (a pursuer also the evader's true goal), level 1
- **estimator**: `EstimatingGamePlayer` with the default candidates, level 1
- **oracle2**, **estimator2**: the same at level 2

The opponent plays its true cost as a nominal `GamePlayer`. Cells are captured /
reached goal / timeout; "true pick" is the share of steps the estimator used the
candidate equal to the real opponent.

**Side A, the pursuer is tested** (columns: the real evader; cautious = evasion 3.2,
reckless = 0.2, eager = goal pull 10)

| pursuer | default | cautious | reckless | eager | all 32 |
|---|---|---|---|---|---|
| nominal | 3/0/5 | 3/0/5 | 2/0/6 | 2/1/5 | 10/1/21 |
| oracle | 0/0/8 | 0/0/8 | 1/0/7 | 1/0/7 | 2/0/30 |
| estimator | 3/0/5 | 4/1/3 | 1/3/4 | 4/1/3 | 12/5/15 |
| oracle2 | 5/0/3 | 5/0/3 | 3/0/5 | 1/0/7 | 14/0/18 |
| **estimator2** | 4/0/4 | 5/0/3 | 3/1/4 | 4/1/3 | **16/2/14** |
| true pick (estimator / estimator2) | 18% / 17% | 27% / 32% | 30% / 35% | 4% / 7% | |

**Side B, the evader is tested** (columns: the real pursuer; gentle = pursuit 0.3 /
terminal 5, aggressive = pursuit 3)

| evader | default | gentle | aggressive | all 24 |
|---|---|---|---|---|
| nominal | 3/0/5 | 1/3/4 | 8/0/0 | 12/3/9 |
| oracle | 3/0/5 | 0/2/6 | 7/0/1 | 10/2/12 |
| estimator | 3/1/4 | 0/3/5 | 6/0/2 | 9/4/11 |
| oracle2 | 6/1/1 | 1/7/0 | 4/2/2 | 11/10/3 |
| **estimator2** | 3/3/2 | 0/8/0 | 6/1/1 | **9/12/3** |
| true pick (estimator / estimator2) | 6% / 9% | 43% / 87% | 13% / 14% | |

**Side C, both drones at the same level** (all 4 evader x 3 pursuer types, 96 games each)

| both drones | captured | reached | timeout |
|---|---|---|---|
| nominal | 39 | 18 | 39 |
| estimator | 46 | 18 | 32 |
| estimator2 | 27 | 51 | 18 |

True pick in side C: estimator pursuer 22% / evader 24%; estimator2 pursuer 22% / evader 37%.
No solver failures in any of the 568 games.

### What it shows

- **Level 2 is what makes the estimator pay off, for both roles.**
  - Pursuer: estimator2 captures 16 of 32 vs 10 for `GamePlayer` and 12 for the level-1
    estimator, and still lets the evader reach its goal only twice.
  - Evader: estimator2 reaches its goal 12 of 24 times vs 3 for `GamePlayer` and 4 for
    the level-1 estimator, while being caught no more often (9 vs 12).
- **Level 2 fixes the "oracle" puzzle.** Knowing the true cost at level 1 made the
  pursuer worse (2 captures of 32; it waited in front of the evader, see above); at
  level 2 it captures 14 of 32. Knowing the opponent's cost is not enough: you also need
  what the opponent believes about you.
- **When both drones reason at level 2, the evader gains most** (51 of 96 reach the goal
  vs 18 at level 1). Not investigated yet why the pursuer's extra level does not
  offset the evader's; the level-2 pursuer was only tested against level-1 evaders
  in side A.
- **The estimator still rarely names the "true" model** (4-37% of steps, except 87% for
  the level-2 evader against the gentle pursuer): several candidates predict almost the
  same short-term motion, and the score rewards prediction accuracy, not the label.
- Caveats: 8 games per cell, so differences of 1-3 games are within noise; the large
  effects (side B reaches 12 vs 3-4, side C reaches 51 vs 18, side A oracle 2 vs 14)
  are well outside it. One geometry (fixed starts, 4 goals), 22 s games, evader slower
  than the pursuer.

The same idea was tested more extensively on a separate 12-state SLSQP implementation
(900 games: pursuer, evader and both estimating, vs an oracle, level 1): there the
estimator matched the oracle when one side estimated and cost about 5% of captures (2%
of target denials) when both did.

## Speed study: learning the opponent's speed and weights (`speed_study.py`)

The study above gave every player the opponent's **true speed limit**. `speed_study.py`
drops that: each candidate model is now a set of weights *and* a speed limit
(1, 2, 3 or 4 m/s, see `with_speeds` in `mpc/estimating_game.py`), scored the same way.
It runs on the current planner (after Kent's linear keep-out slack penalty, 95361c2), so
its "known" rows replace the corresponding numbers above. 280 games, sides A and B,
results in `out_speed_study.csv`:

    python -m mpc.yedil.speed_study --workers 12   # ~1.5 h
    python -m mpc.yedil.speed_study --report

Captured / reached / timeout out of 32 games per row (4 opponents x 4 goals x 2 seeds):

| Model of the opponent              | Pursuer tested (A) | Evader tested (B, 24 games) |
|------------------------------------|--------------------|-----------------------------|
| true speed, nominal weights        | 18 / 1 / 13        | 13 / 3 / 8                  |
| same, level 2                      | 22 / 2 / 8         | 11 / 9 / 4                  |
| too-slow speed (1 / 1.5 m/s)       | 5 / 0 / 27         | 9 / 3 / 12                  |
| speed and weights learned online   | 23 / 1 / 8         | 8 / 1 / 15                  |
| same, level 2                      | 20 / 0 / 12        | 6 / 9 / 9                   |

- **Learning online is as good as being told the speed** (pursuer 23 vs 18 captures,
  within noise), and far better than a wrong belief (5).
- **The speed is found reliably:** the true speed is picked 84-87% of steps by the
  pursuer (mean belief 1.91-1.95 m/s, true 2) and 73-74% by the evader (3.13-3.24 m/s,
  true 3). The exact weights are picked only ~20% of the time, as before.
- **Speed matters much more to the pursuer than to the evader:** a too-slow belief
  costs the pursuer 13 captures but barely changes the evader's outcomes, and learning
  adds nothing for the evader (level 2: 9 goals either way).
- Caveat: 8 games per cell; differences of about 4 games per row are within noise.

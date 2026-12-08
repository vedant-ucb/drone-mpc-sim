# Pursuit-evasion: choosing a controller for each drone

The orange drone is the evader and the blue drone is the pursuer. From `drone-mpc-sim`, with the venv active:

```sh
python   -m drone_control.pursuit --evader game --pursuer game
python   -m drone_control.pursuit --evader mpc --pursuer position --plot paths.png
mjpython -m drone_control.pursuit --evader mpc-reactive --pursuer mpc --view   # macOS viewer
mjpython -m drone_control.pursuit --evader keyboard --pursuer game
mjpython -m drone_control.pursuit --evader ps5 --pursuer position               # needs pygame
```

| `--evader` | What flies it |
|---|---|
| `fixed` | Prescribed path, tracked by `mpc/four_thrust.py` |
| `keyboard`, `ps5` | Teleop (keyboard controls: `TELEOP.md`; `--teleop-speed` sets the top speed) |
| `mpc` | Kent's `Drone_Evader` cost; pursuer forecast from its observed history |
| `mpc-reactive` | Kent's `evader_vs_reactive_pursuer` cost; pursuer forecast by an assumed guard/intercept policy |
| `game` | Game-theoretic MPC |

| `--pursuer` | What flies it |
|---|---|
| `position` | LQR toward the evader's present position; no forecast |
| `mpc` | Existing follower MPC; constant-velocity forecast |
| `game` | Game-theoretic MPC |

`--goal X Y Z` sets the goal of the `mpc`, `mpc-reactive` and `game` evaders (default `-6 -5 2`, behind the pursuer's start). Those runs end at capture (0.4 m) or goal. `--evader-speed` (2 m/s) applies to the same three; `--pursuer-speed` (3 m/s) applies to the `game` pursuer. The `mpc` pursuer keeps its own 4 m/s L1 limit, so it is faster than the `game` pursuer.

## What a game drone knows about the other

`--pursuer-belief` and `--evader-belief` apply to `game` drones (code: `mpc/beliefs.py`).

| Value | Assumption about the other drone |
|---|---|
| `matched` (default) | Its real cost weights and speed limit (for opponents with no such cost, the standard game opponent) |
| `mismatched` | A fixed wrong guess, independent of the real values |
| `estimated` | Nothing: hypotheses are weighted by how well each predicted the observed motion |

`python -m experiments.model_mismatch` compares them over 20 encounters and writes figures to `results/model_mismatch/`.

## The two rules

**No knowledge of the other drone's future.** Every controller gets the other drone's present state only, and keeps its own history. No plan, goal or motor command passes between the drones. A `matched` game drone is additionally told the other's weights and speed limit. The pursuer's view of the evader's position carries the depth-camera noise (`--no-depth` removes it); the evader sees the pursuer's true state.

**Four-thrust model.** Every controller commands four rotor thrusts and predicts with the 12-state hover model of `mpc/four_thrust.py`.

## What changed from the original work

Both colleagues planned with an 8-state model whose inputs are roll, pitch and vertical acceleration. Their costs were moved onto the four-thrust model, so their published numbers do not carry over.

- **Kent** (`mpc/kent/`, `mpc/evader.py`): the evasion and goal terms are the notebooks'. Effort penalties are now on rotor thrust, the horizon is 2.5 s instead of 3 s, and state limits are soft. The first notebook read the pursuer's future path; it now forecasts.
- **Yedil** (`mpc/yedil/game.py`, `mpc/game_theoretic.py`): `game.py` is kept unchanged for reference and does not run here (it needs `quad.py` and JAX). Its default shares each drone's plan with the other, so the port uses its `pursuer_model="model"` option for both players: each solves the opponent's problem itself. The pursuer guesses the evader's goal from its heading. Dominance-region evasion, the value-function terminal cost and the braking tail were not ported.

## Results

One run each, default scenario, `--depth-seed 0`. "Caught" is the time of capture; "goal" the time the evader arrived.

| Evader \ Pursuer | `position` | `mpc` | `game` |
|---|---|---|---|
| `mpc` | goal 8.2 s | caught 3.3 s | caught 4.8 s |
| `mpc-reactive` | neither in 22 s | neither in 22 s | neither in 22 s |
| `game` | goal 8.3 s | caught 2.6 s | caught 2.5 s |

These are single runs with untuned weights, not a ranking. `mpc-reactive` weights evasion heavily (it starts turning away about 3 m out) and was written for a pursuer that guards the goal, which none of these pursuers do.

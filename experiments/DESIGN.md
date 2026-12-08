# Component ladder: experiment design

Written after the calibration pilot and before the evaluation runs.

## Question
What does each layer of the controller buy, against which kind of opponent?

## Pursuer ladder (each rung adds one thing)
| Rung | Adds | Allowed by the project rules |
|---|---|---|
| lqr | nothing: feedback toward the present position | yes |
| hold | an optimised 2.5 s plan and limits (MPC) | yes |
| forecast | prediction from observed motion | yes |
| game-slow, game-fast | prediction by solving the evader's problem, with a wrong belief | yes |
| game-estimated | the same, belief learned in flight | yes |
| game-matched | the same, true evader cost and speed limit | assumes model knowledge |
| game-matched-goal | and the true goal | assumes model and goal knowledge |
| oracle | the evader's actual plan | no: ceiling only |

From `hold` upward the solver, pursuer cost, limits and horizon are identical.

## Opponents (what the evader does)
| Evader | Behaviour |
|---|---|
| ignores | flies to its goal and never looks at the pursuer |
| weaves | the same, swerving on a 3 s period |
| dodges | reacts to a forecast of the pursuer (Kent's cost) |
| strategic | game-theoretic, with the same evasion cost |

## Settings
Pursuer 3 m/s; evader 1.5, 2.0, 2.5 m/s; 30 encounters (indices 1-30) per cell, identical across rungs.
Speeds were chosen from a pilot using only the `forecast` rung on separate encounters (101-112).
A run ends at capture (0.4 m), goal, or 15 s. Drone contact is off.

## Evader side
Same evasion cost; view of the pursuer: blind, forecast, game-slow, game-estimated, game-matched,
oracle (pursuer's plan from one step earlier). Against lqr, forecast and game-matched pursuers at 2.5 m/s.

## Metrics
Primary: capture rate (pursuer) or escape rate (evader). Secondary: capture time, 1 s prediction error.
Differences are paired by encounter, with bootstrap 95% intervals.

## Hypotheses
1. Optimised planning with forecasting beats lqr and hold against every evader.
2. Against `ignores` and `weaves`, game-matched does no better than forecast.
3. Against `dodges` and `strategic`, game-matched does better than forecast.
4. A wrong belief (game-slow or game-fast) does worse than no game (forecast).
5. game-estimated is at least as good as forecast against every evader.
6. Differences grow with evader speed.

"""Game-theoretic MPC that learns the opponent's cost online (Yedil).

``GamePlayer`` (mpc/game_theoretic.py) predicts its opponent by solving the
opponent's planning problem with ONE fixed guess of the opponent's weights (and,
for the pursuer, a guess of the evader's goal from its heading). If that guess
is wrong, the prediction is wrong and nothing corrects it.

``EstimatingGamePlayer`` keeps several candidate opponent models instead. Every
step each candidate predicts the opponent's path (the same best-response solve
as GamePlayer, one ThrustPlanner per candidate). A candidate is scored by how
well the position it predicted ``lag`` steps ago matches where the opponent is
now; scores are exponentially forgotten. The best-scoring candidate's
prediction is the one the player plans against.

Only the opponent's present state is used, as in GamePlayer: no plans, goals or
commands are shared (vedant_notes.md, rule 1). With a single candidate this
player is exactly GamePlayer with that candidate's weights.

Levels of reasoning (``level``):
  1  (default) each candidate opponent reacts to this player's actual last plan,
     exactly as in GamePlayer;
  2  each candidate opponent reacts to what IT would predict this player does:
     this player's best response, as the opponent imagines it (the role's default
     GamePlayer weights; an evader's goal guessed from its heading, as a nominal
     pursuer would), to the opponent's previously predicted path. One extra solve
     per step. Why it matters: a pursuer that knows the evader's true cost and goal
     but reasons at level 1 predicts the evader flying past it toward the goal, so
     it waits in front of the evader; the real evader expects to be charged and
     backs off, and the pursuer never closes in (mpc/yedil/README.md).

A candidate is ``Candidate(weights, goal, name, v_max)``. ``goal`` is the
opponent's goal as the player believes it: ``None`` (no goal, e.g. a pursuer),
``'heading'`` (guessed from the opponent's velocity, GamePlayer's rule) or a fixed
point. ``v_max`` is the opponent's speed limit as the player believes it; ``None``
uses the ``opponent_v_max`` given to the player. ``with_speeds`` crosses a list of
candidates with several speeds, so the speed limit is learned online too.
"""
from dataclasses import dataclass, replace

import numpy as np

from mpc.four_thrust import MPCSolveError
from mpc.game_theoretic import EVADER_WEIGHTS, PURSUER_WEIGHTS, heading_intent
from mpc.thrust_planner import ThrustPlanner, Weights


@dataclass(frozen=True)
class Candidate:
    weights: Weights
    goal: object = None  # None, 'heading' or an (x, y, z) point
    name: str = ''
    v_max: float = None  # the opponent's speed limit; None: the player's opponent_v_max


def with_speeds(candidates, speeds):
    """Every candidate at every speed limit in ``speeds`` (m/s)."""
    return [replace(c, v_max=float(s), name=f'{c.name}, {s:g} m/s'.lstrip(', '))
            for c in candidates for s in speeds]


def evader_candidates():
    """The pursuer's default hypotheses about the evader: evasion weight 0.2 / 0.8 / 3.2
    x goal pull 3 / 10, goal unknown (guessed from heading)."""
    out = []
    for evade in (0.2, 0.8, 3.2):
        for goal, goal_end in ((3., 5.), (10., 16.)):
            w = replace(EVADER_WEIGHTS, evade=evade, goal=goal, goal_end=goal_end)
            out.append(Candidate(w, 'heading', f'evade {evade:g}, goal {goal:g}'))
    return out


def pursuer_candidates():
    """The evader's default hypotheses about the pursuer: pursuit weight 0.3 / 1 / 3
    x terminal weight 5 / 20."""
    out = []
    for pursue in (0.3, 1.0, 3.0):
        for pursue_end in (5., 20.):
            w = replace(PURSUER_WEIGHTS, pursue=pursue, pursue_end=pursue_end)
            out.append(Candidate(w, None, f'pursue {pursue:g}, end {pursue_end:g}'))
    return out


class EstimatingGamePlayer:
    """One player's controller; same ``command`` interface as GamePlayer.

    role: 'pursuer' or 'evader'. weights: this player's own cost (default: the
    GamePlayer weights for the role). candidates: list of Candidate (default:
    evader_candidates() for a pursuer, pursuer_candidates() for an evader).
    lag: steps ahead at which predictions are scored. decay: forgetting factor
    per step for the accumulated prediction errors. level: 1 or 2 (module docstring).
    """

    def __init__(self, role, own_parameters, opponent_parameters, *, v_max, opponent_v_max,
                 goal=None, dt=0.1, horizon=25, weights=None, candidates=None, lag=5, decay=0.8,
                 level=1):
        if role not in ('pursuer', 'evader'):
            raise ValueError("role must be 'pursuer' or 'evader'")
        if role == 'evader' and goal is None:
            raise ValueError('The evader needs a goal')
        if not 1 <= lag <= horizon:
            raise ValueError('lag must be between 1 and the horizon')
        if level not in (1, 2):
            raise ValueError('level must be 1 or 2')
        self.role = role
        self.goal = None if goal is None else np.asarray(goal, dtype=float)
        if weights is None:
            weights = PURSUER_WEIGHTS if role == 'pursuer' else EVADER_WEIGHTS
        if candidates is None:
            candidates = evader_candidates() if role == 'pursuer' else pursuer_candidates()
        if not candidates:
            raise ValueError('At least one candidate opponent model is needed')
        self.candidates = list(candidates)
        self.planner = ThrustPlanner(weights, **own_parameters, v_max=v_max, dt=dt, horizon=horizon)
        for c in self.candidates:
            if c.v_max is not None and not c.v_max > 0:
                raise ValueError('A candidate speed limit must be positive')
        self.models = [ThrustPlanner(c.weights, **opponent_parameters,
                                     v_max=opponent_v_max if c.v_max is None else c.v_max,
                                     dt=dt, horizon=horizon) for c in self.candidates]
        self.lag, self.decay, self.dt, self.level = lag, decay, dt, level
        # Level 2: this player as the opponent imagines it (the role's default weights).
        self.belief = None
        if level == 2:
            nominal = PURSUER_WEIGHTS if role == 'pursuer' else EVADER_WEIGHTS
            self.belief = ThrustPlanner(nominal, **own_parameters, v_max=v_max, dt=dt, horizon=horizon)
            self._belief_thrust = self.belief.hover.copy()
        self.belief_failures = 0
        self._last_prediction = None
        self.errors = np.zeros(len(self.candidates))
        self.choice = 0
        self.choices = []      # the candidate used at every step
        self.model_failures = np.zeros(len(self.candidates), dtype=int)
        self._pending = []     # per step: each candidate's predicted opponent position `lag` steps ahead
        self._own_path = None
        self._opponent_thrust = [m.hover.copy() for m in self.models]

    @property
    def chosen(self):
        return self.candidates[self.choice]

    def _goal_for(self, candidate, opponent_state):
        if candidate.goal is None:
            return None
        if isinstance(candidate.goal, str):
            if candidate.goal != 'heading':
                raise ValueError(f'unknown goal rule {candidate.goal!r}')
            return heading_intent(opponent_state)
        return np.asarray(candidate.goal, dtype=float)

    def _straight_line(self, opponent_state):
        steps = np.arange(self.planner.horizon + 1) * self.dt
        return opponent_state[:3, None] + opponent_state[3:6, None] * steps

    def command(self, own_state, opponent_state, previous_thrust):
        own_state = np.asarray(own_state, dtype=float)
        opponent_state = np.asarray(opponent_state, dtype=float)
        horizon = self.planner.horizon
        if self._own_path is None:
            own_path = np.repeat(own_state[:3, None], horizon + 1, axis=1)
        else:
            own_path = np.hstack((self._own_path[:, 1:], self._own_path[:, -1:]))

        # 1. Score: compare what each candidate predicted `lag` steps ago with where the opponent is.
        if len(self._pending) >= self.lag:
            then = self._pending[-self.lag]
            miss = np.linalg.norm(then - opponent_state[:3], axis=1)
            self.errors = self.decay * self.errors + miss
            self.choice = int(np.argmin(self.errors))

        # 2. Every candidate predicts the opponent's best response to this player's path: its
        #    actual last plan (level 1) or the plan the opponent would expect from it (level 2).
        against = own_path
        if self.level == 2:
            if self._last_prediction is None:
                expected = np.repeat(opponent_state[:3, None], horizon + 1, axis=1)
            else:
                expected = np.hstack((self._last_prediction[:, 1:], self._last_prediction[:, -1:]))
            guess = heading_intent(own_state) if self.role == 'evader' else None
            try:
                self._belief_thrust, imagined = self.belief.plan(own_state, expected, self._belief_thrust, guess)
                against = imagined[:3]
            except MPCSolveError:
                self.belief_failures += 1
                self.belief.reset()
        paths = []
        for i, (candidate, model) in enumerate(zip(self.candidates, self.models)):
            try:
                self._opponent_thrust[i], predicted = model.plan(
                    opponent_state, against, self._opponent_thrust[i],
                    self._goal_for(candidate, opponent_state))
                paths.append(predicted[:3])
            except MPCSolveError:
                self.model_failures[i] += 1
                model.reset()
                paths.append(self._straight_line(opponent_state))
        self._pending.append(np.array([p[:, self.lag] for p in paths]))
        self._pending = self._pending[-self.lag:]
        self.choices.append(self.choice)

        self._last_prediction = paths[self.choice]

        # 3. Best response to the currently best-scoring candidate's prediction.
        thrust, planned = self.planner.plan(own_state, paths[self.choice], previous_thrust, self.goal)
        self._own_path = planned[:3]
        return thrust

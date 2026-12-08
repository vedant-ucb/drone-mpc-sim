"""What a game-theoretic drone knows about the other drone.

``matched``     the other drone's real cost weights and speed limit;
``mismatched``  a fixed wrong assumption, independent of the real values;
``estimated``   no knowledge: several hypotheses are scored against the motion
                actually observed, and their predictions are blended.

The last two receive nothing about the other drone's controller. All three see
its present state only; none is told the evader's goal.
"""
from collections import deque

import numpy as np

from mpc.forecast import HistoryForecast
from mpc.four_thrust import MPCSolveError
from mpc.game_theoretic import GamePlayer
from mpc.thrust_planner import ThrustPlanner, Weights

BELIEFS = ('matched', 'mismatched', 'estimated')

# Wrong on purpose, keyed by the role of the drone being modelled: an evader that
# ignores its pursuer and is slow; a pursuer with no end-of-horizon pull and slow.
MISMATCHED = {
    'evader': (Weights(goal=0.3, goal_end=3., goal_pad=1.), 1.0),
    'pursuer': (Weights(pursue=1.0), 1.5),
}

# Hypotheses for ``estimated``. None equals the weights the game drones fly with.
HYPOTHESES = {
    'evader': {
        'ignores me': Weights(goal=1., goal_end=10., goal_pad=1.),
        'wary': Weights(evade=1.5, goal=1., goal_end=10., goal_pad=1.),
        'very evasive': Weights(evade=5., goal=0.5, goal_end=3., goal_pad=1.),
    },
    'pursuer': {
        'patient': Weights(pursue=1., pursue_end=5.),
        'eager': Weights(pursue=1., pursue_end=40.),
        'aggressive': Weights(pursue=3., pursue_end=10.),
    },
}


class EstimatingPlayer(GamePlayer):
    """Multiple-model estimate of the opponent.

    Every step each hypothesis predicts the opponent's path. ``LAG`` steps later
    the prediction is compared with where the opponent went, and hypotheses are
    weighted by exp(-score / 2 sigma^2). A kinematic forecast (no game at all)
    competes with them. The speed limit is read from the fastest speed seen.
    """

    LAG = 5  # steps (0.5 s) between a prediction and its test
    SIGMA = 0.15  # m
    FORGET = 0.8  # per step
    SPEED_FLOOR, SPEED_MARGIN, SPEED_CAP = 1.0, 0.5, 4.0  # m/s

    def __init__(self, role, own_parameters, opponent_parameters, *, v_max, goal=None,
                 dt=0.1, horizon=25):
        other = 'evader' if role == 'pursuer' else 'pursuer'
        super().__init__(role, own_parameters, opponent_parameters, v_max=v_max,
                         opponent_v_max=self.SPEED_FLOOR, goal=goal, dt=dt, horizon=horizon)
        self._planners = {
            name: ThrustPlanner(weights, **opponent_parameters, v_max=self.SPEED_FLOOR,
                                dt=dt, horizon=horizon)
            for name, weights in HYPOTHESES[other].items()
        }
        self.names = (*self._planners, 'kinematic')
        self._thrusts = {name: p.hover.copy() for name, p in self._planners.items()}
        self._history = HistoryForecast(dt)
        self._pending = deque(maxlen=self.LAG)
        self._score = np.zeros(len(self.names))
        self._peak_speed = 0.
        self.probabilities = np.full(len(self.names), 1. / len(self.names))
        self.speed_estimate = self.SPEED_FLOOR

    def predict_opponent(self, opponent_state, own_path):
        position, velocity = opponent_state[:3], opponent_state[3:6]
        if len(self._pending) == self.LAG:  # The oldest prediction has come due.
            error = np.sum((self._pending[0][:, :, self.LAG] - position)**2, axis=1)
            self._score = self.FORGET * self._score + error
            likelihood = np.exp(-(self._score - self._score.min()) / (2 * self.SIGMA**2))
            self.probabilities = likelihood / likelihood.sum()
        self._peak_speed = max(self._peak_speed, np.linalg.norm(velocity))
        self.speed_estimate = float(np.clip(self._peak_speed + self.SPEED_MARGIN,
                                            self.SPEED_FLOOR, self.SPEED_CAP))

        self._history.observe(position, velocity)
        kinematic = self._history.predict(self.planner.horizon)
        paths = []
        for name, planner in self._planners.items():
            planner.v_max = self.speed_estimate
            try:
                self._thrusts[name], states = planner.plan(
                    opponent_state, own_path, self._thrusts[name], self._intent(opponent_state))
                paths.append(states[:3])
            except MPCSolveError:
                planner.reset()
                paths.append(kinematic)
        paths = np.array([*paths, kinematic])
        self._pending.append(paths)
        return np.tensordot(self.probabilities, paths, axes=1)


def make_game_player(belief, role, own_parameters, opponent_parameters, *, v_max, goal=None,
                     dt=0.1, horizon=25, true_weights=None, true_v_max=None):
    """Build a game drone. ``true_*`` are read only when ``belief`` is 'matched'."""
    common = dict(v_max=v_max, goal=goal, dt=dt, horizon=horizon)
    if belief == 'estimated':
        return EstimatingPlayer(role, own_parameters, opponent_parameters, **common)
    if belief == 'matched':
        weights, speed = true_weights, true_v_max
    elif belief == 'mismatched':
        weights, speed = MISMATCHED['evader' if role == 'pursuer' else 'pursuer']
    else:
        raise ValueError(f'belief is one of {BELIEFS}')
    return GamePlayer(role, own_parameters, opponent_parameters, opponent_weights=weights,
                      opponent_v_max=speed, **common)

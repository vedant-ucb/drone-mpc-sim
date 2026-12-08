"""Game-theoretic MPC, from Yedil's mpc/yedil/game.py, on the four-thrust model.

Each drone solves two problems every step:

1. its own model of the opponent's best response to the path it planned last;
2. its own best response to the path found in 1.

This is game.py's ``pursuer_model="model"``, applied to both players. Its
default, ``"game"``, reads the opponent's actual plan, which this project does
not allow. The two controllers share no plans, goals or commands.

Costs are game.py's: a smoothed-distance pursuit cost, and for the evader a
1/d^2 evasion term plus a pull toward its goal. game.py sums over time (weights
times dt); the weights below are already multiplied by dt = 0.1 s. The pull to
the goal is game.py's distance-linear form, which keeps a far goal from
swamping the evasion term.
"""
import numpy as np

from mpc.thrust_planner import ThrustPlanner, Weights

PURSUER_WEIGHTS = Weights(pursue=1.0, pursue_end=20.)
EVADER_WEIGHTS = Weights(evade=0.8, evade_pad=0.25, goal=0.3, goal_end=3., goal_pad=1.)

INTENT_DISTANCE = 4.0  # m ahead along the observed velocity (game.py "heading")
INTENT_MIN_SPEED = 0.2  # m/s


def heading_intent(state):
    """Guess an evader's goal from its present motion alone."""
    velocity = state[3:6]
    speed = np.linalg.norm(velocity)
    if speed < INTENT_MIN_SPEED:
        return state[:3].copy()
    return state[:3] + INTENT_DISTANCE * velocity / speed


class GamePlayer:
    """One player's controller. ``goal`` is given only to the evader.

    ``opponent_weights`` and ``opponent_v_max`` are what this player *believes*
    about the other one; they need not match what the other drone really uses.
    """

    def __init__(self, role, own_parameters, opponent_parameters, *, v_max, opponent_v_max,
                 goal=None, dt=0.1, horizon=25, opponent_weights=None):
        if role not in ('pursuer', 'evader'):
            raise ValueError("role must be 'pursuer' or 'evader'")
        if role == 'evader' and goal is None:
            raise ValueError('The evader needs a goal')
        self.role = role
        self.goal = None if goal is None else np.asarray(goal, dtype=float)
        own, other = ((PURSUER_WEIGHTS, EVADER_WEIGHTS) if role == 'pursuer'
                      else (EVADER_WEIGHTS, PURSUER_WEIGHTS))
        other = other if opponent_weights is None else opponent_weights
        self.planner = ThrustPlanner(own, **own_parameters, v_max=v_max, dt=dt, horizon=horizon)
        self.opponent = ThrustPlanner(other, **opponent_parameters, v_max=opponent_v_max,
                                      dt=dt, horizon=horizon)
        self._own_path = None
        self._opponent_thrust = self.opponent.hover.copy()
        self.opponent_forecast = None  # 3 x (horizon + 1), the latest belief

    def _intent(self, opponent_state):
        """Where the opponent is assumed to be heading (only an evader has a goal)."""
        return heading_intent(opponent_state) if self.role == 'pursuer' else None

    def predict_opponent(self, opponent_state, own_path):
        """Solve the believed opponent problem against ``own_path``."""
        self._opponent_thrust, predicted = self.opponent.plan(
            opponent_state, own_path, self._opponent_thrust, self._intent(opponent_state))
        return predicted[:3]

    def command(self, own_state, opponent_state, previous_thrust):
        horizon = self.planner.horizon
        if self._own_path is None:
            own_path = np.repeat(own_state[:3, None], horizon + 1, axis=1)
        else:
            own_path = np.hstack((self._own_path[:, 1:], self._own_path[:, -1:]))
        self.opponent_forecast = self.predict_opponent(opponent_state, own_path)
        thrust, planned = self.planner.plan(own_state, self.opponent_forecast,
                                            previous_thrust, self.goal)
        self._own_path = planned[:3]
        return thrust

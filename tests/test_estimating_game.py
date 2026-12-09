"""EstimatingGamePlayer: reduces to GamePlayer with one candidate, picks the candidate
that predicts the opponent best, and survives a candidate's failed solve."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

MODEL = (Path(__file__).resolve().parents[1]
         / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')
HAS_BACKENDS = all(importlib.util.find_spec(m) for m in ('mujoco', 'casadi'))


def parameters():
    from drone_control.mpc_skydio import SkydioFormationSimulation

    simulation = SkydioFormationSimulation(depth=False)
    lead, follower = (vehicle.hover_model_parameters() for vehicle in simulation.vehicles)
    first, second = simulation.observe()
    return lead, follower, first, second


@unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
class EstimatingGamePlayerTests(unittest.TestCase):
    def test_one_default_candidate_is_game_player(self):
        from mpc.estimating_game import Candidate, EstimatingGamePlayer
        from mpc.game_theoretic import EVADER_WEIGHTS, GamePlayer

        lead, follower, evader, pursuer = parameters()
        reference = GamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.)
        player = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                      candidates=[Candidate(EVADER_WEIGHTS, 'heading')])
        thrust = reference.planner.hover.copy()
        for _ in range(3):
            expected = reference.command(pursuer, evader, thrust)
            got = player.command(pursuer, evader, thrust)
            np.testing.assert_allclose(got, expected, atol=1e-8)
            thrust = expected

    def test_picks_the_candidate_that_predicts_the_opponent(self):
        from mpc.estimating_game import Candidate, EstimatingGamePlayer
        from mpc.game_theoretic import EVADER_WEIGHTS

        lead, follower, evader, pursuer = parameters()
        cands = [Candidate(EVADER_WEIGHTS, 'heading', 'still'), Candidate(EVADER_WEIGHTS, 'heading', 'moving')]
        player = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                      candidates=cands, lag=3)
        n, dt, velocity = player.planner.horizon, player.dt, np.array([1.5, 0., 0.])

        def fake(kind):
            def plan(state, other, previous, goal=None):
                steps = np.arange(n + 1) * dt
                motion = velocity if kind == 'moving' else np.zeros(3)
                states = np.zeros((12, n + 1))
                states[:3] = state[:3, None] + motion[:, None] * steps
                return previous, states
            return plan

        for model, c in zip(player.models, cands):
            model.plan = fake(c.name)
        player.planner.plan = lambda s, o, p, g=None: (p, np.repeat(s[:, None], n + 1, axis=1))
        state = evader.copy()
        for _ in range(10):
            player.command(pursuer, state, player.planner.hover)
            state = state.copy()
            state[:3] += velocity * dt                      # the opponent really moves at 1.5 m/s
            state[3:6] = velocity
        self.assertEqual(player.chosen.name, 'moving')
        self.assertLess(player.errors[1], 1e-9)
        self.assertGreater(player.errors[0], 0.1)

    def test_a_failed_candidate_falls_back_to_a_straight_line(self):
        from mpc.estimating_game import EstimatingGamePlayer
        from mpc.four_thrust import MPCSolveError

        lead, follower, evader, pursuer = parameters()
        player = EstimatingGamePlayer('evader', lead, follower, v_max=2., opponent_v_max=3.,
                                      goal=(-6., -5., 2.))
        with patch.object(player.models[0], 'plan', side_effect=MPCSolveError('test')):
            thrust = player.command(evader, pursuer, player.planner.hover)
        self.assertEqual(player.model_failures[0], 1)
        self.assertEqual(thrust.shape, (4,))
        self.assertTrue(np.isfinite(thrust).all())

    def test_level_two_flies_both_roles(self):
        from mpc.estimating_game import EstimatingGamePlayer

        lead, follower, evader, pursuer = parameters()
        chaser = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2., level=2)
        runner = EstimatingGamePlayer('evader', lead, follower, v_max=2., opponent_v_max=3.,
                                      goal=(-6., -5., 2.), level=2)
        for player, own, other in ((chaser, pursuer, evader), (runner, evader, pursuer)):
            thrust = player.planner.hover.copy()
            for _ in range(3):
                thrust = player.command(own, other, thrust)
                self.assertTrue(np.isfinite(thrust).all())
            self.assertEqual(player.belief_failures, 0)

    def test_level_two_predicts_against_the_imagined_plan(self):
        from mpc.estimating_game import Candidate, EstimatingGamePlayer
        from mpc.game_theoretic import EVADER_WEIGHTS

        lead, follower, evader, pursuer = parameters()
        player = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                      candidates=[Candidate(EVADER_WEIGHTS, 'heading')], level=2)
        n = player.planner.horizon
        imagined = np.full((12, n + 1), 7.)
        seen = []
        player.belief.plan = lambda s, o, p, g=None: (p, imagined)
        player.models[0].plan = lambda s, o, p, g=None: (seen.append(o.copy()) or p, np.zeros((12, n + 1)))
        player.command(pursuer, evader, player.planner.hover)
        np.testing.assert_allclose(seen[0], imagined[:3])

    def test_rejects_bad_settings(self):
        from mpc.estimating_game import EstimatingGamePlayer

        lead, follower, *_ = parameters()
        with self.assertRaises(ValueError):
            EstimatingGamePlayer('evader', lead, follower, v_max=2., opponent_v_max=3.)  # no goal
        with self.assertRaises(ValueError):
            EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2., candidates=[])
        with self.assertRaises(ValueError):
            EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2., level=3)
        from mpc.estimating_game import Candidate
        from mpc.game_theoretic import EVADER_WEIGHTS
        with self.assertRaises(ValueError):
            EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                 candidates=[Candidate(EVADER_WEIGHTS, 'heading', v_max=0.)])

    def test_candidate_speeds_set_the_opponent_models(self):
        from mpc.estimating_game import EstimatingGamePlayer, evader_candidates, with_speeds

        lead, follower, *_ = parameters()
        base = evader_candidates()[:2]
        cands = with_speeds(base, (1., 3.))
        self.assertEqual(len(cands), 4)
        self.assertEqual([c.v_max for c in cands], [1., 3., 1., 3.])
        self.assertEqual([c.weights for c in cands], [base[0].weights] * 2 + [base[1].weights] * 2)
        player = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                      candidates=cands + base[:1])
        self.assertEqual([m.v_max for m in player.models], [1., 3., 1., 3., 2.])


if __name__ == '__main__':
    unittest.main()

"""Component ladder: what does each layer of the pursuit controller buy?

    python -m experiments.ladder pilot     # calibrate difficulty with the MPC baseline only
    python -m experiments.ladder run       # full experiment
    python -m experiments.ladder_report    # tables from the saved runs
    python -m experiments.ladder_plots     # figures in results/ladder/

Every pursuer rung from ``hold`` up uses one solver, cost, limits and horizon.
Only the prediction of the evader changes. The evader side does the same.
Drone-to-drone contact is off. Design: experiments/DESIGN.md.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from drone_control.pursuit import PursuitSimulation
from experiments.model_mismatch import KnowsGoal, PlainMPC, scenario
from mpc.beliefs import MISMATCHED, EstimatingPlayer
from mpc.evader import DIRECT_WEIGHTS, DirectEvader
from mpc.four_thrust import target_trajectory
from mpc.game_theoretic import PURSUER_WEIGHTS, GamePlayer
from mpc.thrust_planner import ThrustPlanner, Weights

OUT = Path(__file__).resolve().parents[1] / 'results' / 'ladder'
PURSUER_SPEED = 3.0
SECONDS = 15.
SCENARIOS = range(1, 31)  # evaluation
PILOT = range(101, 113)  # never reused for evaluation
SPEEDS = (1.5, 2.0, 2.5)  # evader speed limit, m/s
EVADER_SIDE_SPEED = 2.5

PURSUERS = ('lqr', 'hold', 'forecast', 'game-slow', 'game-fast', 'game-estimated',
            'game-matched', 'game-matched-goal', 'oracle')
EVADERS = ('ignores', 'weaves', 'dodges', 'strategic')
EVADER_BRAINS = ('blind', 'forecast', 'game-slow', 'game-estimated', 'game-matched', 'oracle')
CHASERS = ('lqr', 'forecast', 'game-matched')

GOAL_ONLY = Weights(goal=5., goal_end=15.)
# The two fixed wrong beliefs about an evader: too slow and passive, or too fast and evasive.
WRONG = {'game-slow': MISMATCHED['evader'],
         'game-fast': (Weights(evade=15., evade_pad=0.1, goal=1., goal_end=3.), 4.0)}


class GoalFlyer:
    """An evader that never looks at the pursuer. With ``weave`` it also swerves."""

    def __init__(self, parameters, goal, speed, dt, *, weave=False, phase=0.):
        self.planner = ThrustPlanner(GOAL_ONLY, **parameters, v_max=speed, dt=dt)
        self.goal, self.weave, self.phase, self.dt, self.tick = goal, weave, phase, dt, 0

    def command(self, own, other, previous):
        target = self.goal
        offset = self.goal - own[:3]
        distance = np.linalg.norm(offset)
        if self.weave and distance > 3.:
            ahead = offset / distance
            side = np.cross(ahead, [0., 0., 1.])
            side /= max(np.linalg.norm(side), 1e-9)
            swing = np.sin(2 * np.pi * self.tick * self.dt / 3. + self.phase)
            target = own[:3] + 3. * ahead + 2. * swing * side
        self.tick += 1
        return self.planner.plan(own, np.zeros((3, self.planner.horizon + 1)), previous, target)[0]


class Hold(PlainMPC):
    """MPC that assumes the other drone stays where it is now."""

    def command(self, own, other, previous):
        self.opponent_forecast = np.repeat(other[:3, None], self.planner.horizon + 1, axis=1)
        return self.planner.plan(own, self.opponent_forecast, previous)[0]


class ReadsPlan(PlainMPC):
    """Ceiling only: reads the other drone's own plan, which the rules forbid."""

    def __init__(self, parameters, dt, plan):
        super().__init__(parameters, dt)
        self.plan = plan

    def command(self, own, other, previous):
        self.opponent_forecast = self.plan()
        if self.opponent_forecast is None:
            self.opponent_forecast = np.repeat(other[:3, None], self.planner.horizon + 1, axis=1)
        return self.planner.plan(own, self.opponent_forecast, previous)[0]


def make_evader(kind, lead, follower, goal, speed, dt, phase):
    if kind in ('ignores', 'weaves'):
        return GoalFlyer(lead, goal, speed, dt, weave=kind == 'weaves', phase=phase)
    if kind == 'dodges':
        return DirectEvader(lead, goal, v_max=speed, dt=dt)
    player = GamePlayer('evader', lead, follower, v_max=speed, goal=goal, dt=dt,
                        opponent_v_max=PURSUER_SPEED)
    player.planner = ThrustPlanner(DIRECT_WEIGHTS, **lead, v_max=speed, dt=dt)
    return player


def make_pursuer(kind, sim, follower, lead, evader_kind, goal, speed):
    """``matched`` means the evader's real cost and speed limit."""
    dt = sim.dt
    weights = GOAL_ONLY if evader_kind in ('ignores', 'weaves') else DIRECT_WEIGHTS
    common = dict(v_max=PURSUER_SPEED, dt=dt)
    if kind == 'hold':
        return Hold(follower, dt)
    if kind == 'forecast':
        return PlainMPC(follower, dt)
    if kind == 'oracle':
        def plan():
            guess = sim.evader.planner._guess
            return None if guess is None else guess[0][:3]
        return ReadsPlan(follower, dt, plan)
    if kind in WRONG:
        w, v = WRONG[kind]
        return GamePlayer('pursuer', follower, lead, opponent_weights=w, opponent_v_max=v, **common)
    if kind == 'game-estimated':
        return EstimatingPlayer('pursuer', follower, lead, **common)
    if kind == 'game-matched':
        return GamePlayer('pursuer', follower, lead, opponent_weights=weights,
                          opponent_v_max=speed, **common)
    return KnowsGoal('pursuer', follower, lead, opponent_weights=weights, opponent_v_max=speed,
                     true_goal=goal, **common)


def make_evader_brain(kind, sim, lead, follower, goal, speed):
    """Evader controllers with one shared cost; only their view of the pursuer differs."""
    dt = sim.dt
    if kind == 'blind':
        return GoalFlyer(lead, goal, speed, dt)
    if kind == 'forecast':
        return DirectEvader(lead, goal, v_max=speed, dt=dt)
    if kind == 'oracle':
        def plan():
            guess = getattr(sim.chaser, 'planner', None)
            guess = None if guess is None else guess._guess
            if guess is None:
                return None
            path = guess[0][:3]  # made one step ago
            return np.hstack((path[:, 1:], path[:, -1:]))
        brain = ReadsPlan(lead, dt, plan)
        brain.planner = ThrustPlanner(DIRECT_WEIGHTS, **lead, v_max=speed, dt=dt)
        original = brain.planner.plan
        brain.planner.plan = lambda s, o, p, g=None: original(s, o, p, goal)
        return brain
    if kind == 'game-estimated':
        player = EstimatingPlayer('evader', lead, follower, v_max=speed, goal=goal, dt=dt)
    else:
        w, v = MISMATCHED['pursuer'] if kind == 'game-slow' else (PURSUER_WEIGHTS, PURSUER_SPEED)
        player = GamePlayer('evader', lead, follower, v_max=speed, goal=goal, dt=dt,
                            opponent_weights=w, opponent_v_max=v)
    player.planner = ThrustPlanner(DIRECT_WEIGHTS, **lead, v_max=speed, dt=dt)
    return player


def fly(job, trace=None):
    """Fly one encounter. ``trace`` (a list) collects (evader, follower) positions."""
    side, mine, other, speed, index = job
    start, goal = scenario(index)
    chaser_kind, evader_kind = (mine, other) if side == 'pursuer' else (other, mine)
    sim = PursuitSimulation('mpc', 'position' if chaser_kind == 'lqr' else 'game',
                            goal=goal, depth_seed=index)
    lead, follower = (v.hover_model_parameters() for v in sim.vehicles)
    sim.plant.reset(lead_position=target_trajectory(0.)[0][:, 0], follower_position=start)
    sim.plant.model.geom_contype[:] = 0
    sim.plant.model.geom_conaffinity[:] = 0
    sim.min_separation = float(np.linalg.norm(sim.observe()[0][:3] - sim.observe()[1][:3]))
    phase = np.random.default_rng(index).uniform(0, 2 * np.pi)
    if side == 'pursuer':
        sim.evader = make_evader(evader_kind, lead, follower, goal, speed, sim.dt, phase)
        if chaser_kind != 'lqr':
            sim.chaser = make_pursuer(chaser_kind, sim, follower, lead, evader_kind, goal, speed)
    else:
        sim.evader = make_evader_brain(evader_kind, sim, lead, follower, goal, speed)
        if chaser_kind == 'forecast':
            sim.chaser = PlainMPC(follower, sim.dt)
        elif chaser_kind == 'game-matched':
            sim.chaser = GamePlayer('pursuer', follower, lead, v_max=PURSUER_SPEED, dt=sim.dt,
                                    opponent_weights=DIRECT_WEIGHTS, opponent_v_max=speed)

    positions, views = [sim.observe()[0][:3]], []
    if trace is not None:
        trace.append([s[:3].copy() for s in sim.observe()])
    while sim.time < SECONDS - 1e-9:
        sim.step()
        positions.append(sim.observe()[0][:3])
        if trace is not None:
            trace.append([s[:3].copy() for s in sim.observe()])
        if side == 'pursuer' and chaser_kind != 'lqr':
            views.append(sim.chaser.opponent_forecast[:, 10].copy())
        if sim.capture_time is not None or sim.goal_time is not None:
            break
    errors = [float(np.linalg.norm(v - positions[t + 10]))
              for t, v in enumerate(views) if t + 10 < len(positions)]
    return dict(side=side, mine=mine, other=other, speed=speed, scenario=index,
                captured=sim.capture_time is not None, time=sim.capture_time,
                goal=sim.goal_time is not None, closest=sim.min_separation,
                error=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                failures=sum(sim.solve_failures))


def run(jobs, path):
    started = time.time()
    results = []
    with Pool(10) as pool, path.open('w') as log:
        for k, result in enumerate(pool.imap_unordered(fly, jobs), 1):
            results.append(result)
            log.write(json.dumps(result) + '\n')
            if k % 200 == 0:
                log.flush()
                print(f'{k}/{len(jobs)} runs, {time.time() - started:.0f} s', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'run'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == 'pilot':
        jobs = [('pursuer', 'forecast', e, v, i)
                for e in EVADERS for v in (1.5, 2.0, 2.5, 2.8) for i in PILOT]
        results = run(jobs, OUT / 'pilot.jsonl')
        for e in EVADERS:
            for v in (1.5, 2.0, 2.5, 2.8):
                rows = [r for r in results if r['other'] == e and r['speed'] == v]
                print(f'{e:10s} {v} caught {sum(r["captured"] for r in rows):2d}/{len(rows)} '
                      f'goal {sum(r["goal"] for r in rows)}')
    else:
        jobs = [('pursuer', p, e, v, i)
                for p in PURSUERS for e in EVADERS for v in SPEEDS for i in SCENARIOS]
        jobs += [('evader', b, c, EVADER_SIDE_SPEED, i)
                 for b in EVADER_BRAINS for c in CHASERS for i in SCENARIOS
                 if not (b == 'oracle' and c == 'lqr')]  # LQR has no plan to read
        run(jobs, OUT / 'runs.jsonl')


if __name__ == '__main__':
    main()

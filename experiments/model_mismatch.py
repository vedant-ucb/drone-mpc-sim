"""Fly the same encounters with different knowledge of the other drone.

    python -m experiments.model_mismatch            # run, summarise and plot

A: fixed-path evader against several pursuers, 12 s.
B: several evaders against a matched game pursuer, to capture or goal.
C: one wrong assumption at a time, game against game.

Drone-to-drone contact is switched off so that a bump does not decide the paths.
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from drone_control.mpc_skydio import FOLLOWER_START, follower_reference
from drone_control.pursuit import DEFAULT_GOAL, PursuitSimulation
from mpc.beliefs import MISMATCHED
from mpc.forecast import HistoryForecast
from mpc.four_thrust import target_trajectory
from mpc.game_theoretic import EVADER_WEIGHTS, PURSUER_WEIGHTS, GamePlayer
from mpc.thrust_planner import ThrustPlanner

OUT = Path(__file__).resolve().parents[1] / 'results' / 'model_mismatch'
SCENARIOS = 20
EVADER_SPEED, PURSUER_SPEED = 2.0, 3.0

CASES = {
    'A': {  # name: (evader mode, evader belief, pursuer case)
        'mpc': ('fixed', None, 'mpc'),
        'plain': ('fixed', None, 'plain'),
        'matched': ('fixed', None, 'matched'),
        'mismatched': ('fixed', None, 'mismatched'),
        'estimated': ('fixed', None, 'estimated'),
        'oracle': ('fixed', None, 'oracle'),
    },
    'B': {
        'fixed': ('fixed', None, 'matched'),
        'mpc': ('mpc', None, 'matched'),
        'mismatched': ('game', 'mismatched', 'matched'),
        'matched': ('game', 'matched', 'matched'),
        'estimated': ('game', 'estimated', 'matched'),
    },
    'C': {
        'P wrong speed': ('game', 'matched', 'wrong-speed'),
        'P wrong weights': ('game', 'matched', 'wrong-weights'),
        'P told the goal': ('game', 'matched', 'true-goal'),
        'P mismatched': ('game', 'matched', 'mismatched'),
        'P estimated': ('game', 'matched', 'estimated'),
        'E wrong speed': ('game', 'wrong-speed', 'matched'),
        'E wrong weights': ('game', 'wrong-weights', 'matched'),
    },
}


def scenario(index):
    """Follower start and evader goal. Index 0 is the command-line default."""
    if index == 0:
        return FOLLOWER_START.copy(), np.array(DEFAULT_GOAL)
    rng = np.random.default_rng(1000 + index)
    start = rng.uniform([-2., -6., 1.], [6., 6., 4.])
    bearing, reach = rng.uniform(0., 2 * np.pi), rng.uniform(10., 16.)
    lead = target_trajectory(0.)[0][:, 0]
    goal = [lead[0] + reach * np.cos(bearing), lead[1] + reach * np.sin(bearing),
            rng.uniform(1.5, 4.)]
    return start, np.array(goal)


class PlainMPC:
    """The game pursuer's cost and limits, with a kinematic forecast instead of the game."""

    def __init__(self, parameters, dt):
        self.planner = ThrustPlanner(PURSUER_WEIGHTS, **parameters, v_max=PURSUER_SPEED, dt=dt)
        self.history = HistoryForecast(dt)

    def command(self, own, other, previous):
        self.history.observe(other[:3], other[3:6])
        self.opponent_forecast = self.history.predict(self.planner.horizon)
        return self.planner.plan(own, self.opponent_forecast, previous)[0]


class Oracle(PlainMPC):
    """Reference only: reads the fixed evader's future path, which the rules forbid."""

    def __init__(self, parameters, dt):
        super().__init__(parameters, dt)
        self.tick, self.dt = 0, dt

    def command(self, own, other, previous):
        times = self.dt * (self.tick + np.arange(self.planner.horizon + 1))
        self.opponent_forecast = target_trajectory(times)[0]
        self.tick += 1
        return self.planner.plan(own, self.opponent_forecast, previous)[0]


class KnowsGoal(GamePlayer):
    def __init__(self, *args, true_goal, **kwargs):
        super().__init__(*args, **kwargs)
        self.true_goal = true_goal

    def _intent(self, opponent_state):
        return self.true_goal


def build(evader, evader_belief, pursuer, index):
    start, goal = scenario(index)
    game_pursuer = pursuer in ('matched', 'mismatched', 'estimated')
    sim = PursuitSimulation(
        evader, 'mpc' if pursuer == 'mpc' else 'game', goal=goal, depth_seed=index,
        evader_speed=EVADER_SPEED, pursuer_speed=PURSUER_SPEED,
        pursuer_belief=pursuer if game_pursuer else 'matched',
        evader_belief=evader_belief if evader_belief in ('mismatched', 'estimated') else 'matched')
    lead, follower = (v.hover_model_parameters() for v in sim.vehicles)
    sim.plant.reset(lead_position=target_trajectory(0.)[0][:, 0], follower_position=start)
    sim.plant.model.geom_contype[:] = 0
    sim.plant.model.geom_conaffinity[:] = 0
    first, second = sim.observe()
    sim.min_separation = float(np.linalg.norm(first[:3] - second[:3]))

    # One-factor-at-a-time variants.
    common = dict(dt=sim.dt)
    wrong_weights, wrong_speed = MISMATCHED['evader']
    if pursuer == 'plain':
        sim.chaser = PlainMPC(follower, sim.dt)
    elif pursuer == 'oracle':
        sim.chaser = Oracle(follower, sim.dt)
    elif pursuer == 'wrong-speed':
        sim.chaser = GamePlayer('pursuer', follower, lead, v_max=PURSUER_SPEED,
                                opponent_v_max=wrong_speed, **common)
    elif pursuer == 'wrong-weights':
        sim.chaser = GamePlayer('pursuer', follower, lead, v_max=PURSUER_SPEED,
                                opponent_v_max=EVADER_SPEED, opponent_weights=wrong_weights, **common)
    elif pursuer == 'true-goal':
        sim.chaser = KnowsGoal('pursuer', follower, lead, v_max=PURSUER_SPEED,
                               opponent_v_max=EVADER_SPEED, true_goal=goal, **common)
    wrong_weights, wrong_speed = MISMATCHED['pursuer']
    if evader_belief in ('wrong-speed', 'wrong-weights'):
        speed = wrong_speed if evader_belief == 'wrong-speed' else PURSUER_SPEED
        weights = wrong_weights if evader_belief == 'wrong-weights' else PURSUER_WEIGHTS
        sim.evader = GamePlayer('evader', lead, follower, v_max=EVADER_SPEED, goal=goal,
                                opponent_v_max=speed, opponent_weights=weights, **common)
    return sim, goal


def fly(job):
    experiment, name, index = job
    evader, evader_belief, pursuer = CASES[experiment][name]
    sim, goal = build(evader, evader_belief, pursuer, index)
    seconds = 12. if experiment == 'A' else 15.
    positions = [np.array([s[:3] for s in sim.observe()])]
    pursuer_views, evader_views, probabilities = [], [], []
    while sim.time < seconds - 1e-9:
        sim.step()
        positions.append(np.array([s[:3] for s in sim.observe()]))
        if sim.chaser is not None and pursuer != 'mpc':
            pursuer_views.append(sim.chaser.opponent_forecast.copy())
        else:
            p, v = sim.leader_estimate
            pursuer_views.append(follower_reference(p, v, sim.dt, 25)[:3])
        if isinstance(sim.evader, GamePlayer):
            evader_views.append(sim.evader.opponent_forecast.copy())
        if pursuer == 'estimated':
            probabilities.append((*sim.chaser.probabilities, sim.chaser.speed_estimate))
        if experiment != 'A' and (sim.capture_time is not None or sim.goal_time is not None):
            break
    positions = np.array(positions)

    def errors(views, other, step):
        out = [np.linalg.norm(view[:, step] - positions[t + step, other])
               for t, view in enumerate(views) if t + step < len(positions)]
        return out

    result = dict(experiment=experiment, case=name, scenario=index, positions=positions,
                  capture=sim.capture_time, goal=sim.goal_time, closest=sim.min_separation,
                  failures=sum(sim.solve_failures), probabilities=np.array(probabilities))
    for step, label in ((10, '1s'), (25, '2.5s')):
        result[f'pursuer_error_{label}'] = errors(pursuer_views, 0, step)
        result[f'evader_error_{label}'] = errors(evader_views, 1, step) if evader_views else []
    return result


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def summarise(results):
    table = {(r['experiment'], r['case'], r['scenario']): r for r in results}
    reference = {'A': 'matched', 'B': 'matched', 'C': ('B', 'matched')}
    summary = {}
    for experiment, cases in CASES.items():
        for name in cases:
            runs = [table[experiment, name, i] for i in range(SCENARIOS)]
            deviation = {0: [], 1: []}
            peak = {0: [], 1: []}
            for i, run in enumerate(runs):
                ref = table[('B', 'matched', i) if experiment == 'C' else (experiment, 'matched', i)]
                n = min(len(run['positions']), len(ref['positions']))
                for drone in (0, 1):
                    d = np.linalg.norm(run['positions'][:n, drone] - ref['positions'][:n, drone], axis=1)
                    deviation[drone].append(d.mean())
                    peak[drone].append(d.max())
            caught = [r['capture'] for r in runs if r['capture'] is not None]
            gaps = [np.mean(np.linalg.norm(r['positions'][60:, 0] - r['positions'][60:, 1], axis=1))
                    for r in runs] if experiment == 'A' else []
            summary[f'{experiment}:{name}'] = dict(
                caught=len(caught), reached_goal=sum(r['goal'] is not None for r in runs),
                capture_time=float(np.mean(caught)) if caught else None,
                closest=float(np.mean([r['closest'] for r in runs])),
                gap_after_6s=float(np.mean(gaps)) if gaps else None,
                evader_deviation=float(np.mean(deviation[0])), evader_peak=float(np.mean(peak[0])),
                pursuer_deviation=float(np.mean(deviation[1])), pursuer_peak=float(np.mean(peak[1])),
                failures=int(sum(r['failures'] for r in runs)),
                **{key: rms(np.concatenate([r[key] for r in runs]))
                   for key in ('pursuer_error_1s', 'pursuer_error_2.5s',
                               'evader_error_1s', 'evader_error_2.5s')})
    return summary


STYLE = {'mpc': ('#7f7f7f', ':'), 'plain': ('#8c564b', '-.'), 'matched': ('#1f77b4', '-'),
         'mismatched': ('#d62728', '-'), 'estimated': ('#2ca02c', '-'), 'oracle': ('#000000', '--'),
         'fixed': ('#ff7f0e', '-.')}
LABEL = {'mpc': 'MPC', 'plain': 'same-cost MPC', 'matched': 'game matched',
         'mismatched': 'game mismatched', 'estimated': 'game estimated',
         'oracle': 'oracle (reference)', 'fixed': 'fixed path'}


def plot(results, index=0):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    table = {(r['experiment'], r['case'], r['scenario']): r for r in results}
    for experiment, drone, title in (('A', 1, 'A: fixed-path evader, six pursuer cases'),
                                     ('B', 0, 'B: five evaders, matched game pursuer')):
        figure = Figure(figsize=(14, 9), layout='constrained')
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        _, goal = scenario(index)
        for name in CASES[experiment]:
            run = table[experiment, name, index]
            p, (color, line) = run['positions'], STYLE[name]
            t = 0.1 * np.arange(len(p))
            axes[0, 0].plot(*p[:, drone, :2].T, color=color, ls=line, label=LABEL[name])
            if experiment == 'B':
                axes[0, 1].plot(*p[:, 1, :2].T, color=color, ls=line)
            else:
                axes[0, 1].plot(t, p[:, drone, 2], color=color, ls=line)
            axes[1, 0].plot(t, np.linalg.norm(p[:, 0] - p[:, 1], axis=1), color=color, ls=line)
            ref = table[experiment, 'matched', index]['positions']
            n = min(len(p), len(ref))
            if name != 'matched':
                axes[1, 1].plot(t[:n], np.linalg.norm(p[:n, drone] - ref[:n, drone], axis=1),
                                color=color, ls=line)
        if experiment == 'A':
            axes[0, 0].plot(*table['A', 'matched', index]['positions'][:, 0, :2].T,
                            color='#ff7f0e', lw=3, alpha=0.6, label='evader (fixed)')
            titles = ('Pursuer paths, top view', 'Pursuer altitude', 'Gap to evader',
                      'Pursuer deviation from game matched')
        else:
            axes[0, 0].plot(*goal[:2], 'g*', ms=15, label='goal')
            titles = ('Evader paths, top view', 'Pursuer paths, top view', 'Gap between drones',
                      'Evader deviation from game matched')
        for axis, text in zip(axes.flat, titles):
            axis.set_title(text)
            axis.grid(alpha=0.3)
        axes[0, 0].set(xlabel='x [m]', ylabel='y [m]')
        if experiment == 'B':
            axes[0, 1].set(xlabel='x [m]', ylabel='y [m]')
        else:
            axes[0, 1].set(xlabel='t [s]', ylabel='z [m]')
        axes[1, 0].set(xlabel='t [s]', ylabel='m')
        axes[1, 0].axhline(0.4, color='k', lw=0.8)
        axes[1, 1].set(xlabel='t [s]', ylabel='m')
        axes[0, 0].legend(fontsize=9)
        figure.suptitle(f'{title} (scenario {index})')
        figure.savefig(OUT / f'experiment_{experiment}.png', dpi=130)

    from mpc.beliefs import HYPOTHESES
    run = table['A', 'estimated', index]
    figure = Figure(figsize=(12, 4), layout='constrained')
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    t = 0.1 * np.arange(len(run['probabilities']))
    for k, name in enumerate((*HYPOTHESES['evader'], 'kinematic')):
        left.plot(t, run['probabilities'][:, k], label=name)
    left.set(title="Estimator: weight on each hypothesis", xlabel='t [s]')
    left.legend()
    right.plot(t, run['probabilities'][:, -1])
    right.set(title='Estimator: evader speed limit [m/s]', xlabel='t [s]')
    figure.savefig(OUT / 'estimator.png', dpi=130)


def main():
    jobs = [(e, name, i) for e, cases in CASES.items() for name in cases for i in range(SCENARIOS)]
    started = time.time()
    with Pool(9) as pool:
        results = []
        for k, result in enumerate(pool.imap_unordered(fly, jobs), 1):
            results.append(result)
            if k % 40 == 0:
                print(f'{k}/{len(jobs)} runs, {time.time() - started:.0f} s', flush=True)
    summary = summarise(results)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    np.savez_compressed(OUT / 'scenario0_paths.npz', **{
        f'{r["experiment"]}:{r["case"]}': r['positions'] for r in results if r['scenario'] == 0})
    plot(results)
    for key, row in summary.items():
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    r0 = {(r['experiment'], r['case']): r for r in results if r['scenario'] == 0}
    for key, r in r0.items():
        print('scenario0', key, 'capture', r['capture'], 'goal', r['goal'])


if __name__ == '__main__':
    main()

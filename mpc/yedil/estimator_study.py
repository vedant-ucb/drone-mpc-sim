"""Does learning the opponent's cost online help? GamePlayer vs EstimatingGamePlayer in
the project's MuJoCo pursuit world (drone_control/pursuit.py).

    python -m mpc.yedil.estimator_study [--workers 12] [--seconds 22]   -> out_estimator_study.csv
    python -m mpc.yedil.estimator_study --report                        (tables from the CSV)

Each drone predicts the other by solving the other's MPC problem with some guess
of its cost. Three information levels for the drone being tested:
  nominal    GamePlayer as it is: one fixed guess (the default weights; a pursuer
             guesses the evader's goal from its heading)
  oracle     knows the opponent's true weights (and a pursuer the evader's true goal)
  estimator  EstimatingGamePlayer: six candidate models, the best predictor picked online
  oracle2, estimator2   the same, reasoning one level deeper (level=2): the opponent is
             predicted reacting to what it expects this drone to do
The opponent plays its own true cost with the nominal guess about the tested drone.

Side A, the pursuer is tested; real evader types: default (evade 0.8, goal 3),
  cautious (evade 3.2), reckless (evade 0.2), eager (goal 10 / goal_end 16).
Side B, the evader is tested; real pursuer types: default (pursue 1, end 20),
  gentle (pursue 0.3, end 5), aggressive (pursue 3, end 20).
Side C, both drones use the same level (nominal, estimator, estimator2),
  every evader type x every pursuer type.
Variation: four evader goals x two depth-sensor noise seeds = 8 runs per cell.
Speeds: the project's defaults, evader 2 m/s, pursuer 3 m/s; 22 s per game.
"""
import argparse
import csv
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

GOALS = [(-6., -5., 2.), (-6., 2., 2.), (-4., -8., 3.), (-8., -2., 4.)]
SEEDS = [0, 1]
EVADER_TYPES = ['default', 'cautious', 'reckless', 'eager']
PURSUER_TYPES = ['default', 'gentle', 'aggressive']
LEVELS = ['nominal', 'oracle', 'estimator', 'oracle2', 'estimator2']
C_LEVELS = ['nominal', 'estimator', 'estimator2']
CSV = os.path.join(ROOT, 'out_estimator_study.csv')
FIELDS = ['side', 'level', 'evader', 'pursuer', 'goal', 'seed', 'outcome', 't', 'min_sep',
          'goal_dist', 'fails', 'pursuer_true_pick', 'evader_true_pick']


def evader_weights(kind):
    from mpc.game_theoretic import EVADER_WEIGHTS as W
    return {'default': W, 'cautious': replace(W, evade=3.2), 'reckless': replace(W, evade=0.2),
            'eager': replace(W, goal=10., goal_end=16.)}[kind]


def pursuer_weights(kind):
    from mpc.game_theoretic import PURSUER_WEIGHTS as W
    return {'default': W, 'gentle': replace(W, pursue=0.3, pursue_end=5.),
            'aggressive': replace(W, pursue=3.)}[kind]


def jobs():
    out = []
    for g in range(len(GOALS)):
        for s in SEEDS:
            out += [('A', lv, e, 'default', g, s) for lv in LEVELS for e in EVADER_TYPES]
            out += [('B', lv, 'default', p, g, s) for lv in LEVELS for p in PURSUER_TYPES]
            out += [('C', lv, e, p, g, s) for lv in C_LEVELS
                    for e in EVADER_TYPES for p in PURSUER_TYPES]
    return out


def true_index(candidates, weights, goal_rule=None):
    for i, c in enumerate(candidates):
        if c.weights == weights:
            return i
    return None


def run(job, seconds=22.):
    import numpy as np
    from drone_control.pursuit import PursuitSimulation
    from mpc.estimating_game import (Candidate, EstimatingGamePlayer, evader_candidates,
                                     pursuer_candidates)
    from mpc.game_theoretic import EVADER_WEIGHTS, PURSUER_WEIGHTS

    side, level, ek, pk, g, seed = job
    goal = GOALS[g]
    sim = PursuitSimulation('game', 'game', goal=goal, evader_speed=2., pursuer_speed=3.,
                            depth=True, depth_seed=seed)
    lead, follower = (v.hover_model_parameters() for v in sim.vehicles)
    ew, pw = evader_weights(ek), pursuer_weights(pk)
    p_level = level if side in ('A', 'C') else 'nominal'      # the pursuer's information level
    e_level = level if side in ('B', 'C') else 'nominal'      # the evader's information level
    p_depth, e_depth = (2 if lv.endswith('2') else 1 for lv in (p_level, e_level))
    p_level, e_level = p_level.rstrip('2'), e_level.rstrip('2')
    p_cands = {'nominal': [Candidate(EVADER_WEIGHTS, 'heading')],
               'oracle': [Candidate(ew, goal)], 'estimator': evader_candidates()}[p_level]
    e_cands = {'nominal': [Candidate(PURSUER_WEIGHTS, None)],
               'oracle': [Candidate(pw, None)], 'estimator': pursuer_candidates()}[e_level]
    sim.evader = EstimatingGamePlayer('evader', lead, follower, v_max=2., opponent_v_max=3., goal=goal,
                                      dt=sim.dt, weights=ew, candidates=e_cands, level=e_depth)
    sim.chaser = EstimatingGamePlayer('pursuer', follower, lead, v_max=3., opponent_v_max=2.,
                                      dt=sim.dt, weights=pw, candidates=p_cands, level=p_depth)
    while not sim.done and sim.time < seconds - 1e-9:
        sim.step()
    outcome = 'captured' if sim.capture_time is not None else 'reached' if sim.goal_time is not None else 'timeout'
    t = sim.capture_time if sim.capture_time is not None else sim.goal_time if sim.goal_time is not None else sim.time

    def pick(player, weights, used):
        if used != 'estimator':
            return ''
        i = true_index(player.candidates, weights)
        ch = np.array(player.choices[player.lag:])
        return '' if i is None or not len(ch) else round(float(np.mean(ch == i)), 2)

    return dict(side=side, level=level, evader=ek, pursuer=pk, goal=g, seed=seed, outcome=outcome,
                t=round(float(t), 2), min_sep=round(sim.min_separation, 2),
                goal_dist=round(float(np.linalg.norm(sim.observe()[0][:3] - np.array(goal))), 2),
                fails=sum(sim.solve_failures),
                pursuer_true_pick=pick(sim.chaser, ew, p_level),
                evader_true_pick=pick(sim.evader, pw, e_level))


def load():
    if not os.path.exists(CSV):
        return []
    with open(CSV, newline='') as f:
        return [dict(r, goal=int(r['goal']), seed=int(r['seed'])) for r in csv.DictReader(f)]


def cell(rows):
    return '/'.join(str(sum(r['outcome'] == o for r in rows)) for o in ('captured', 'reached', 'timeout'))


def pick_mean(rows, key):
    v = [float(r[key]) for r in rows if r[key] != '']
    return f'{sum(v) / len(v):.2f}' if v else ''


def report(rows):
    n = len(GOALS) * len(SEEDS)
    print(f'captured/reached/timeout out of {n} runs per cell (4 goals x 2 noise seeds)')
    print("levels: nominal = GamePlayer, oracle = knows the true cost, estimator = EstimatingGamePlayer; "
          "'2' = reasoning one level deeper")
    for side, who, types, key, tk in (('A', 'PURSUER', EVADER_TYPES, 'evader', 'pursuer_true_pick'),
                                      ('B', 'EVADER', PURSUER_TYPES, 'pursuer', 'evader_true_pick')):
        sel = [r for r in rows if r['side'] == side]
        if not sel:
            continue
        print(f'\nSide {side}: the {who} is tested (columns = the real opponent)')
        print(f"{'':>12}" + ''.join(f'{t:>12}' for t in types) + f"{'all':>12}")
        for lv in LEVELS:
            rr = [r for r in sel if r['level'] == lv]
            if rr:
                print(f'{lv:>12}' + ''.join(f'{cell([r for r in rr if r[key] == t]):>12}' for t in types) + f'{cell(rr):>12}')
        for lv in ('estimator', 'estimator2'):
            est = [r for r in sel if r['level'] == lv]
            if est:
                print(f"{'true pick ' + lv[9:]:>12}" + ''.join(f'{pick_mean([r for r in est if r[key] == t], tk):>12}' for t in types))
    sel = [r for r in rows if r['side'] == 'C']
    if sel:
        print('\nSide C: both drones at the same level; rows = real evader, columns = real pursuer; cell = '
              + ' | '.join(C_LEVELS))
        print(f"{'':>10}" + ''.join(f'{p:>28}' for p in PURSUER_TYPES))
        for e in EVADER_TYPES:
            print(f'{e:>10}' + ''.join(
                f"{' | '.join(cell([r for r in sel if r['level'] == lv and r['evader'] == e and r['pursuer'] == p]) for lv in C_LEVELS):>28}"
                for p in PURSUER_TYPES))
        for lv in C_LEVELS:
            rr = [r for r in sel if r['level'] == lv]
            if rr:
                print(f'  {lv}: {cell(rr)} of {len(rr)}')
        for lv in ('estimator', 'estimator2'):
            est = [r for r in sel if r['level'] == lv]
            if est:
                print(f"  {lv} picked the true model: pursuer {pick_mean(est, 'pursuer_true_pick')}, "
                      f"evader {pick_mean(est, 'evader_true_pick')}")
    if rows:
        print('\nsolve failures (runs with any):', sum(int(r['fails']) > 0 for r in rows), 'of', len(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seconds', type=float, default=22.)
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    rows = load()
    if not a.report:
        done = {(r['side'], r['level'], r['evader'], r['pursuer'], r['goal'], r['seed']) for r in rows}
        todo = [j for j in jobs() if j not in done]
        todo.sort(key=lambda j: not j[1].startswith('estimator'))
        print(len(todo), 'runs to do,', len(rows), 'already done', flush=True)
        new = not os.path.exists(CSV)
        with open(CSV, 'a', newline='') as f, ProcessPoolExecutor(
                a.workers, mp_context=multiprocessing.get_context('spawn')) as ex:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            futures = [ex.submit(run, j, a.seconds) for j in todo]
            for n, fu in enumerate(as_completed(futures), 1):
                r = fu.result()
                w.writerow(r)
                f.flush()
                rows.append(r)
                print(f"[{n}/{len(todo)}] {r['side']} {r['level']} evader={r['evader']} pursuer={r['pursuer']} "
                      f"goal {r['goal']} seed {r['seed']}: {r['outcome']} {r['t']} s", flush=True)
    report(rows)

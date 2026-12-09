"""Learning the opponent's speed limit as well as its cost, in the project's MuJoCo
pursuit world. Same games as estimator_study.py (sides A and B), but the tested
drone is no longer given the opponent's true speed limit.

    python -m mpc.yedil.speed_study [--workers 12] [--seconds 22]   -> out_speed_study.csv
    python -m mpc.yedil.speed_study --report

Cases for the tested drone (the opponent always plays its true cost and speed,
with the nominal guess about the tested drone, as in estimator_study.py):
  known      nominal weights, the opponent's TRUE speed limit (= estimator_study 'nominal')
  known2     the same, reasoning at level 2
  slow       nominal weights, a fixed too-slow speed belief: the pursuer believes the
             evader flies 1.0 m/s (real 2), the evader believes the pursuer 1.5 m/s (real 3)
  learned    EstimatingGamePlayer over the six weight candidates x speeds 1, 2, 3, 4 m/s
             (24 candidates); speed and weights both picked online, level 1
  learned2   the same at level 2

Side A, the pursuer is tested against the evader types of estimator_study.py; side B,
the evader is tested against its pursuer types. Four goals x two noise seeds per cell.
"""
import argparse
import csv
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from mpc.yedil.estimator_study import (EVADER_TYPES, GOALS, PURSUER_TYPES, SEEDS,  # noqa: E402
                                       cell, evader_weights, pursuer_weights)

LEVELS = ['known', 'known2', 'slow', 'learned', 'learned2']
SPEEDS = (1., 2., 3., 4.)
EVADER_SPEED, PURSUER_SPEED = 2., 3.
SLOW_BELIEF = {'pursuer': 1.0, 'evader': 1.5}   # what the tested drone wrongly believes
CSV = os.path.join(ROOT, 'out_speed_study.csv')
FIELDS = ['side', 'level', 'evader', 'pursuer', 'goal', 'seed', 'outcome', 't', 'min_sep',
          'goal_dist', 'fails', 'true_speed_pick', 'true_model_pick', 'mean_speed_belief']


def jobs():
    out = []
    for g in range(len(GOALS)):
        for s in SEEDS:
            out += [('A', lv, e, 'default', g, s) for lv in LEVELS for e in EVADER_TYPES]
            out += [('B', lv, 'default', p, g, s) for lv in LEVELS for p in PURSUER_TYPES]
    return out


def run(job, seconds=22.):
    import numpy as np
    from drone_control.pursuit import PursuitSimulation
    from mpc.estimating_game import (Candidate, EstimatingGamePlayer, evader_candidates,
                                     pursuer_candidates, with_speeds)
    from mpc.game_theoretic import EVADER_WEIGHTS, PURSUER_WEIGHTS

    side, level, ek, pk, g, seed = job
    goal = GOALS[g]
    sim = PursuitSimulation('game', 'game', goal=goal, evader_speed=EVADER_SPEED,
                            pursuer_speed=PURSUER_SPEED, depth=True, depth_seed=seed)
    lead, follower = (v.hover_model_parameters() for v in sim.vehicles)
    ew, pw = evader_weights(ek), pursuer_weights(pk)
    tested = 'pursuer' if side == 'A' else 'evader'
    true_opp_speed = EVADER_SPEED if tested == 'pursuer' else PURSUER_SPEED
    nominal = (Candidate(EVADER_WEIGHTS, 'heading') if tested == 'pursuer'
               else Candidate(PURSUER_WEIGHTS, None))
    base = evader_candidates() if tested == 'pursuer' else pursuer_candidates()
    cands = {'known': [nominal],
             'slow': [Candidate(nominal.weights, nominal.goal, v_max=SLOW_BELIEF[tested])],
             'learned': with_speeds(base, SPEEDS)}[level.rstrip('2')]
    depth = 2 if level.endswith('2') else 1
    opp_nominal = {'pursuer': [Candidate(PURSUER_WEIGHTS, None)],
                   'evader': [Candidate(EVADER_WEIGHTS, 'heading')]}
    if tested == 'pursuer':
        sim.chaser = EstimatingGamePlayer('pursuer', follower, lead, v_max=PURSUER_SPEED,
                                          opponent_v_max=EVADER_SPEED, dt=sim.dt, weights=pw,
                                          candidates=cands, level=depth)
        sim.evader = EstimatingGamePlayer('evader', lead, follower, v_max=EVADER_SPEED,
                                          opponent_v_max=PURSUER_SPEED, goal=goal, dt=sim.dt,
                                          weights=ew, candidates=opp_nominal['pursuer'])
        player, true_w = sim.chaser, ew
    else:
        sim.evader = EstimatingGamePlayer('evader', lead, follower, v_max=EVADER_SPEED,
                                          opponent_v_max=PURSUER_SPEED, goal=goal, dt=sim.dt,
                                          weights=ew, candidates=cands, level=depth)
        sim.chaser = EstimatingGamePlayer('pursuer', follower, lead, v_max=PURSUER_SPEED,
                                          opponent_v_max=EVADER_SPEED, dt=sim.dt, weights=pw,
                                          candidates=opp_nominal['evader'])
        player, true_w = sim.evader, pw
    while not sim.done and sim.time < seconds - 1e-9:
        sim.step()
    outcome = ('captured' if sim.capture_time is not None
               else 'reached' if sim.goal_time is not None else 'timeout')
    t = (sim.capture_time if sim.capture_time is not None
         else sim.goal_time if sim.goal_time is not None else sim.time)

    speed_pick = model_pick = mean_belief = ''
    ch = np.array(player.choices[player.lag:], dtype=int)
    if level.startswith('learned') and len(ch):
        speeds = np.array([c.v_max for c in player.candidates])[ch]
        right_w = np.array([c.weights == true_w for c in player.candidates])[ch]
        speed_pick = round(float(np.mean(speeds == true_opp_speed)), 2)
        model_pick = round(float(np.mean((speeds == true_opp_speed) & right_w)), 2)
        mean_belief = round(float(np.mean(speeds)), 2)
    return dict(side=side, level=level, evader=ek, pursuer=pk, goal=g, seed=seed, outcome=outcome,
                t=round(float(t), 2), min_sep=round(sim.min_separation, 2),
                goal_dist=round(float(np.linalg.norm(sim.observe()[0][:3] - np.array(goal))), 2),
                fails=sum(sim.solve_failures), true_speed_pick=speed_pick,
                true_model_pick=model_pick, mean_speed_belief=mean_belief)


def load():
    if not os.path.exists(CSV):
        return []
    with open(CSV, newline='') as f:
        return [dict(r, goal=int(r['goal']), seed=int(r['seed'])) for r in csv.DictReader(f)]


def mean(rows, key):
    v = [float(r[key]) for r in rows if r[key] != '']
    return f'{sum(v) / len(v):.2f}' if v else ''


def report(rows):
    n = len(GOALS) * len(SEEDS)
    print(f'captured/reached/timeout out of {n} runs per cell (4 goals x 2 noise seeds)')
    print('known = true speed, nominal weights; slow = too-slow speed belief; '
          "learned = weights and speed picked online; '2' = level 2")
    for side, who, types, key in (('A', 'PURSUER', EVADER_TYPES, 'evader'),
                                  ('B', 'EVADER', PURSUER_TYPES, 'pursuer')):
        sel = [r for r in rows if r['side'] == side]
        if not sel:
            continue
        print(f'\nSide {side}: the {who} is tested (columns = the real opponent)')
        print(f"{'':>12}" + ''.join(f'{t:>12}' for t in types) + f"{'all':>12}")
        for lv in LEVELS:
            rr = [r for r in sel if r['level'] == lv]
            if rr:
                print(f'{lv:>12}' + ''.join(f'{cell([r for r in rr if r[key] == t]):>12}'
                                            for t in types) + f'{cell(rr):>12}')
        for lv in ('learned', 'learned2'):
            est = [r for r in sel if r['level'] == lv]
            for label, k in (('true speed', 'true_speed_pick'), ('true model', 'true_model_pick'),
                             ('mean speed', 'mean_speed_belief')):
                if est:
                    print(f"{label + ' ' + lv[7:]:>12}"
                          + ''.join(f'{mean([r for r in est if r[key] == t], k):>12}' for t in types)
                          + f'{mean(est, k):>12}')
    if rows:
        print('\nsolve failures (runs with any):', sum(int(r['fails']) > 0 for r in rows), 'of', len(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seconds', type=float, default=22.)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--only', help='run a single job "SIDE,LEVEL,EVADER,PURSUER,GOAL,SEED" and print it')
    a = ap.parse_args()
    if a.only:
        s, lv, e, p, g, sd = a.only.split(',')
        import time
        t0 = time.time()
        print(run((s, lv, e, p, int(g), int(sd)), a.seconds), f'{time.time() - t0:.0f} s wall')
        sys.exit()
    rows = load()
    if not a.report:
        done = {(r['side'], r['level'], r['evader'], r['pursuer'], r['goal'], r['seed']) for r in rows}
        todo = [j for j in jobs() if j not in done]
        todo.sort(key=lambda j: not j[1].startswith('learned'))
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
                print(f"[{n}/{len(todo)}] {r['side']} {r['level']} evader={r['evader']} "
                      f"pursuer={r['pursuer']} goal {r['goal']} seed {r['seed']}: "
                      f"{r['outcome']} {r['t']} s", flush=True)
    report(rows)

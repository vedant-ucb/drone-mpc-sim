"""Tables and figures from results/ladder/runs.jsonl.

    python -m experiments.ladder_report
"""
import json

import numpy as np

from experiments.ladder import CHASERS, EVADER_BRAINS, EVADERS, OUT, PURSUERS, SPEEDS

REACTIVE, PASSIVE = ('dodges', 'strategic'), ('ignores', 'weaves')


def load():
    return [json.loads(line) for line in (OUT / 'runs.jsonl').read_text().splitlines()]


def select(runs, side, mine, others, speeds):
    rows = [r for r in runs if r['side'] == side and r['mine'] == mine
            and r['other'] in others and r['speed'] in speeds]
    return sorted(rows, key=lambda r: (r['other'], r['speed'], r['scenario']))


def paired(a, b, value, draws=4000):
    """Mean of value(a) - value(b), resampling whole encounters (95% interval)."""
    assert [(r['other'], r['speed'], r['scenario']) for r in a] == \
           [(r['other'], r['speed'], r['scenario']) for r in b]
    delta = np.array([value(x) - value(y) for x, y in zip(a, b)], dtype=float)
    index = np.array([r['scenario'] for r in a])
    groups = [delta[index == i] for i in np.unique(index)]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    pick = np.random.default_rng(0).integers(0, len(groups), (draws, len(groups)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    return 100 * delta.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def captured(r):
    return r['captured']


def near(r):
    return r['closest'] <= 0.6


def main():
    runs = load()
    print('runs', len(runs), 'solver failures', sum(r['failures'] for r in runs))
    print('\n== capture rate % (all speeds), then prediction error m')
    print(f'{"rung":18s}' + ''.join(f'{e:>11s}' for e in EVADERS) + '   |  error')
    for p in PURSUERS:
        cells, errors = [], []
        for e in EVADERS:
            rows = select(runs, 'pursuer', p, (e,), SPEEDS)
            cells.append(100 * np.mean([captured(r) for r in rows]))
            known = [r['error'] for r in rows if r['error'] is not None]
            errors.append(np.sqrt(np.mean(np.square(known))) if known else float('nan'))
        print(f'{p:18s}' + ''.join(f'{c:11.0f}' for c in cells) + '   | ' + ' '.join(f'{x:.2f}' for x in errors))

    print('\n== capture rate % by speed (pooled evaders), and median capture time')
    for p in PURSUERS:
        line = []
        for v in SPEEDS:
            rows = select(runs, 'pursuer', p, EVADERS, (v,))
            times = [r['time'] for r in rows if r['captured']]
            line.append(f'{v}: {100 * np.mean([captured(r) for r in rows]):3.0f}% t={np.median(times):.1f}')
        print(f'{p:18s}' + '   '.join(line))
    print('\n== capture rate % by rung x evader x speed')
    for p in PURSUERS:
        print(f'{p:18s}' + ' | '.join(
            ' '.join(f'{100 * np.mean([captured(r) for r in select(runs, "pursuer", p, (e,), (v,))]):3.0f}'
                     for v in SPEEDS) for e in EVADERS))

    steps = [('hold', 'lqr'), ('forecast', 'hold'), ('game-matched', 'forecast'),
             ('game-matched-goal', 'game-matched'), ('game-slow', 'forecast'),
             ('game-fast', 'forecast'), ('game-estimated', 'forecast'),
             ('game-estimated', 'game-matched'), ('oracle', 'forecast')]
    for label, value in (('capture 0.4 m', captured), ('closest <= 0.6 m', near)):
        print(f'\n== paired differences, percentage points [95% CI], {label}')
        for a, b in steps:
            out = []
            for name, group in (('passive', PASSIVE), ('reactive', REACTIVE), *((e, (e,)) for e in EVADERS)):
                m, lo, hi = paired(select(runs, 'pursuer', a, group, SPEEDS),
                                   select(runs, 'pursuer', b, group, SPEEDS), value)
                out.append(f'{name} {m:+.0f} [{lo:+.0f},{hi:+.0f}]')
            print(f'{a} - {b}: ' + '; '.join(out))

    print('\n== evader escape rate % (not captured), and reached goal %')
    for brain in EVADER_BRAINS:
        line = []
        for c in CHASERS:
            rows = [r for r in runs if r['side'] == 'evader' and r['mine'] == brain and r['other'] == c]
            if rows:
                line.append(f'{c}: {100 * np.mean([not r["captured"] for r in rows]):3.0f} '
                            f'(goal {100 * np.mean([r["goal"] for r in rows]):3.0f})')
        print(f'{brain:16s}' + '   '.join(line))
    print('\n== evader paired escape differences vs forecast')
    for brain in EVADER_BRAINS:
        if brain == 'forecast':
            continue
        out = []
        for c in CHASERS:
            a = sorted((r for r in runs if r['side'] == 'evader' and r['mine'] == brain and r['other'] == c),
                       key=lambda r: r['scenario'])
            b = sorted((r for r in runs if r['side'] == 'evader' and r['mine'] == 'forecast' and r['other'] == c),
                       key=lambda r: r['scenario'])
            if a:
                m, lo, hi = paired(a, b, lambda r: not r['captured'])
                out.append(f'{c} {m:+.0f} [{lo:+.0f},{hi:+.0f}]')
        print(f'{brain}: ' + '; '.join(out))


if __name__ == '__main__':
    main()

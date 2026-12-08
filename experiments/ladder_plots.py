"""Figures for the component ladder, saved in results/ladder/.

    python -m experiments.ladder_plots

Rates come from runs.jsonl. Flight paths are not stored there, so the example
encounters are re-flown and checked against the saved outcome.
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.ladder import CHASERS, EVADER_BRAINS, EVADERS, OUT, PURSUERS, SPEEDS, fly
from experiments.ladder_report import captured, load, paired, select
from experiments.model_mismatch import scenario

BLUE, ORANGE, AQUA, YELLOW, GREEN = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#008300'
GREY = '#6b6b6b'
NAMES = {'lqr': 'Position control', 'hold': 'MPC, no forecast', 'forecast': 'MPC + forecast',
         'game-slow': 'Game, assumes slow', 'game-fast': 'Game, assumes fast',
         'game-estimated': 'Game, estimated', 'game-matched': 'Game, matched',
         'game-matched-goal': 'Game, matched + goal', 'oracle': 'Reads true plan (ceiling)'}
BRAINS = {'blind': 'Ignores pursuer', 'forecast': 'MPC + forecast', 'game-slow': 'Game, assumes slow',
          'game-estimated': 'Game, estimated', 'game-matched': 'Game, matched',
          'oracle': 'Reads true plan (ceiling)'}
TITLES = {e: f'Evader {e}' for e in EVADERS}

plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9,
                     'axes.titlesize': 10, 'axes.grid': True, 'grid.alpha': 0.25,
                     'axes.axisbelow': True, 'savefig.dpi': 150})


def save(figure, name):
    figure.savefig(OUT / name, bbox_inches='tight')
    plt.close(figure)
    print('saved', OUT / name)


def capture_rates(runs):
    figure, axes = plt.subplots(1, 4, figsize=(13, 4), sharey=True, sharex=True)
    for axis, evader in zip(axes, EVADERS):
        rates = [100 * np.mean([captured(r) for r in select(runs, 'pursuer', p, (evader,), SPEEDS)])
                 for p in PURSUERS]
        colors = [GREY if p == 'oracle' else BLUE for p in PURSUERS]
        bars = axis.barh([NAMES[p] for p in PURSUERS], rates, color=colors, height=0.7)
        axis.bar_label(bars, fmt='%.0f', padding=2, fontsize=8)
        axis.set(title=TITLES[evader], xlim=(0, 100), xlabel='caught, %')
        axis.grid(axis='y', visible=False)
    axes[0].invert_yaxis()
    figure.suptitle('How often each follower catches each evader (90 flights per bar)')
    figure.tight_layout()
    save(figure, 'capture_rates.png')


def component_value(runs):
    steps = [('forecast', 'hold', 'Add a forecast'),
             ('game-matched', 'forecast', 'Add the game (true model)'),
             ('game-matched-goal', 'game-matched', 'Also know the goal'),
             ('game-estimated', 'forecast', 'Game with estimated model'),
             ('game-slow', 'forecast', 'Game assuming too slow'),
             ('game-fast', 'forecast', 'Game assuming too fast'),
             ('oracle', 'forecast', 'Ceiling: reads true plan')]
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True, sharex=True)
    for axis, evader in zip(axes, EVADERS):
        for row, (a, b, _) in enumerate(steps):
            mean, low, high = paired(select(runs, 'pursuer', a, (evader,), SPEEDS),
                                     select(runs, 'pursuer', b, (evader,), SPEEDS), captured)
            clear = low > 0 or high < 0
            axis.plot([low, high], [row, row], color=BLUE, lw=2)
            axis.plot(mean, row, 'o', ms=7, color=BLUE, mfc=BLUE if clear else 'white', mew=1.5)
            axis.annotate(f'{mean:+.0f}', (mean, row), xytext=(0, 6), textcoords='offset points',
                          ha='center', fontsize=8)
        axis.axvline(0, color='black', lw=0.8)
        axis.set(title=TITLES[evader], xlabel='change in captures, points')
    axes[0].set_yticks(range(len(steps)), [label for _, _, label in steps])
    axes[0].set_ylim(len(steps) - 0.5, -0.8)
    figure.suptitle('What each change is worth (95% interval; hollow dot = could be zero)')
    figure.tight_layout()
    save(figure, 'component_value.png')


def capture_by_speed(runs):
    series = [('forecast', BLUE, 'o'), ('game-matched', AQUA, 's'),
              ('game-estimated', YELLOW, '^'), ('game-slow', GREEN, 'D')]
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for axis, evader in zip(axes, EVADERS):
        for kind, color, marker in series:
            rates = [100 * np.mean([captured(r) for r in select(runs, 'pursuer', kind, (evader,), (v,))])
                     for v in SPEEDS]
            axis.plot(SPEEDS, rates, color=color, marker=marker, ms=7, lw=2, label=NAMES[kind])
        axis.set(title=TITLES[evader], xlabel='evader speed limit, m/s', xticks=SPEEDS, ylim=(-3, 103))
    axes[0].set_ylabel('caught, %')
    figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False,
                  bbox_to_anchor=(0.5, -0.07))
    figure.suptitle('Capture rate against evader speed (follower limit 3 m/s, 30 flights per point)')
    figure.tight_layout()
    save(figure, 'capture_by_speed.png')


def evader_escape(runs):
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True, sharex=True)
    for axis, chaser in zip(axes, CHASERS):
        rates = []
        for brain in EVADER_BRAINS:
            rows = [r for r in runs if r['side'] == 'evader' and r['mine'] == brain and r['other'] == chaser]
            rates.append(100 * np.mean([not r['captured'] for r in rows]) if rows else np.nan)
        bars = axis.barh([BRAINS[b] for b in EVADER_BRAINS], np.nan_to_num(rates),
                         color=[GREY if b == 'oracle' else ORANGE for b in EVADER_BRAINS], height=0.7)
        axis.bar_label(bars, ['not run' if np.isnan(v) else f'{v:.0f}' for v in rates], padding=2, fontsize=8)
        axis.set(title=f'against {NAMES[chaser]}', xlim=(0, 112), xlabel='escaped, %')
        axis.grid(axis='y', visible=False)
    axes[0].invert_yaxis()
    figure.suptitle('How often each evader escapes (30 flights per bar, 2.5 m/s)')
    figure.tight_layout()
    save(figure, 'evader_escape.png')


# (file, heading, evader, follower A, follower B, A caught?, B caught?)
EXAMPLES = [
    ('forecast', 'Forecasting matters', 'ignores', 'hold', 'forecast', False, True),
    ('game', 'Game helps against a dodger', 'dodges', 'forecast', 'game-matched', False, True),
    ('mismatch', 'A wrong model hurts', 'dodges', 'game-slow', 'game-estimated', False, True),
    ('game_loses', 'Counter-example: game does worse', 'strategic', 'forecast', 'game-matched', True, False),
]


def pick(runs, evader, a, b, a_caught, b_caught):
    """First encounter with this pair of outcomes, trying 2.0 m/s first."""
    for speed in (2.0, 2.5, 1.5):
        for x, y in zip(select(runs, 'pursuer', a, (evader,), (speed,)),
                        select(runs, 'pursuer', b, (evader,), (speed,))):
            if x['captured'] == a_caught and y['captured'] == b_caught:
                return x, y
    raise LookupError(f'no encounter for {a} vs {b} against {evader}')


def trajectories(runs):
    for name, heading, evader, a, b, a_caught, b_caught in EXAMPLES:
        saved = pick(runs, evader, a, b, a_caught, b_caught)
        speed, index = saved[0]['speed'], saved[0]['scenario']
        goal = scenario(index)[1]
        flights = []
        for row in saved:
            trace = []
            result = fly(('pursuer', row['mine'], evader, speed, index), trace=trace)
            assert result['captured'] == row['captured'], 'replay differs from saved run'
            flights.append((row['mine'], result, np.array(trace)))

        figure, axes = plt.subplots(1, 3, figsize=(13, 4))
        points = np.vstack([f[2].reshape(-1, 3) for f in flights] + [goal[None]])[:, :2]
        low, high = points.min(0) - 0.7, points.max(0) + 0.7
        for axis, (kind, result, path) in zip(axes, flights):
            for drone, color, label in ((0, ORANGE, 'evader'), (1, BLUE, 'follower')):
                xy = path[:, drone, :2]
                axis.plot(*xy.T, color=color, lw=2, label=label)
                axis.plot(*xy[0], 'o', color=color, ms=7)
                axis.plot(*xy[-1], 'X', color=color, ms=9, mec='white')
                axis.plot(*xy[::20].T, '.', color='black', ms=4)  # every 2 s
            axis.plot(*goal[:2], '*', color='black', ms=13, label='evader goal')
            outcome = f'caught at {result["time"]:.1f} s' if result['captured'] else 'not caught'
            axis.set(title=f'{NAMES[kind]}: {outcome}', xlabel='x, m', ylabel='y, m',
                     xlim=(low[0], high[0]), ylim=(low[1], high[1]))
            axis.set_aspect('equal', adjustable='datalim')
        axes[0].legend(frameon=False, fontsize=8)
        for (kind, _, path), style in zip(flights, ('--', '-')):
            distance = np.linalg.norm(path[:, 0] - path[:, 1], axis=1)
            axes[2].plot(0.1 * np.arange(len(path)), distance, style, color=BLUE, lw=2, label=NAMES[kind])
        axes[2].axhline(0.4, color='black', lw=0.8, ls=':')
        axes[2].annotate('caught below 0.4 m', (0, 0.4), xytext=(2, 3), textcoords='offset points', fontsize=8)
        axes[2].set(title='Separation in 3D', xlabel='time, s', ylabel='distance, m', ylim=(0, None))
        axes[2].legend(frameon=False, fontsize=8)
        figure.suptitle(f'{heading} (evader {evader}, {speed} m/s, encounter {index}; '
                        'top view, circle = start, X = end, dots every 2 s)')
        figure.tight_layout()
        save(figure, f'paths_{name}.png')


def main():
    runs = load()
    capture_rates(runs)
    component_value(runs)
    capture_by_speed(runs)
    evader_escape(runs)
    trajectories(runs)


if __name__ == '__main__':
    main()

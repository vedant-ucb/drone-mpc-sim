"""Run the 8-state interceptor MPC against the predefined 3D target path."""
import argparse

import numpy as np

from mpc.interceptor import simulate


def plot(r, save=None):
    import matplotlib.pyplot as plt
    t, x, u = r['t'], r['x'], r['u']
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    ax.plot(*r['p_target'], color='tab:orange', lw=2.5, label='Target (predefined)')
    ax.plot(*x[:3], color='tab:blue', lw=2.5, label='Interceptor (MPC)')
    ax.set(xlabel='x [m]', ylabel='y [m]', zlabel='z [m]', title='3D trajectories')
    ax.legend()
    rows = [(r['separation'], 'Separation [m]', 0.4),
            (r['relative_speed'], 'Relative speed [m/s]', 0.5),
            (r['speed'], 'Interceptor speed [m/s]', r['planner'].v_max)]
    for i, (y, label, line) in enumerate(rows):
        a = fig.add_subplot(4, 2, 2 * i + 2)
        a.plot(t, y, lw=2)
        a.axhline(line, ls='--', color='gray')
        a.set(ylabel=label)
    a = fig.add_subplot(4, 2, 8)
    a.step(t[:-1], np.rad2deg(u[0]), where='post', label=r'$\phi_d$ [deg]')
    a.step(t[:-1], np.rad2deg(u[1]), where='post', label=r'$\theta_d$ [deg]')
    a.step(t[:-1], u[2], where='post', label='T [m/s²]')
    a.set(xlabel='Time [s]')
    a.legend()
    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    else:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='8-state 3D interceptor MPC demo.')
    parser.add_argument('--plot', action='store_true', help='show trajectory and metric plots')
    parser.add_argument('--snapshot', metavar='PREFIX', help='save PREFIX_intercept.png instead')
    args = parser.parse_args()

    r = simulate()
    u = r['u']
    print(f"Max interceptor speed: {r['speed'].max():.3f} m/s (limit {r['planner'].v_max} m/s)")
    print(f"Min / final separation: {r['separation'].min():.3f} / {r['separation'][-1]:.3f} m")
    print(f"Final relative speed:  {r['relative_speed'][-1]:.3f} m/s")
    print('Rendezvous:', f"YES by t={r['rendezvous_time']:.2f} s"
          if r['rendezvous_time'] is not None else 'NO within simulation')
    print(f"Max |phi_d|, |theta_d|: {np.rad2deg(np.abs(u[0]).max()):.2f}, "
          f"{np.rad2deg(np.abs(u[1]).max()):.2f} deg")
    if args.snapshot:
        import matplotlib
        matplotlib.use('Agg')
        plot(r, save=f'{args.snapshot}_intercept.png')
        print(f'Saved {args.snapshot}_intercept.png')
    elif args.plot:
        plot(r)

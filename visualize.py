"""Visualization helpers: MuJoCo scene decorations, live viewer, snapshots, plots."""
import time as wallclock

import numpy as np

COLORS_HEX = ('#3380F2', '#FA8C26')  # match simulators.mujoco_vertical.COLORS
FORMATION_COLORS = ((0.95, 0.36, 0.07), (0.12, 0.46, 0.85))  # lead, follower


# ---------------------------------------------------------------- MuJoCo 3D

def setup_camera(cam):
    cam.lookat[:] = (0.6, 0.2, 1.6)
    cam.distance = 4.6
    cam.azimuth = 90 + 12
    cam.elevation = -16


def draw_trails(scn, history, lane_x, colors, max_points=80):
    """Append fading trail capsules for each drone's recent altitude history."""
    import mujoco
    t = history.get('t', [])
    if len(t) < 2:
        return
    for i, x in enumerate(lane_x):
        h = history['height'][i][-max_points:]
        # Scroll the trail in -x like a strip chart: newest point at the drone.
        n = len(h)
        for k in range(n - 1):
            if scn.ngeom >= scn.maxgeom:
                return
            a = (k + 1) / n
            p0 = np.array([x - 0.012 * (n - 1 - k), 0.0, h[k]])
            p1 = np.array([x - 0.012 * (n - 2 - k), 0.0, h[k + 1]])
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                np.zeros(3), np.zeros(9),
                                np.array([*colors[i], 0.15 + 0.75 * a], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006 + 0.006 * a, p0, p1)
            scn.ngeom += 1


def draw_formation_trails(scene, positions):
    """Draw actual world-space trails for (sample, vehicle, xyz) positions."""
    import mujoco

    scene.ngeom = 0
    segments = min(len(positions) - 1, scene.maxgeom // 2, 300)
    if segments < 1:
        return
    samples = np.linspace(0, len(positions) - 1, segments + 1, dtype=int)
    paths = np.asarray(positions)[samples]
    for path, color in zip(paths.transpose(1, 0, 2), FORMATION_COLORS):
        rgba = np.array([*color, 0.9], dtype=np.float32)
        for start, end in zip(path[:-1], path[1:]):
            if np.array_equal(start, end):
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, start, end)
            scene.ngeom += 1


def draw_goal(scene, goal):
    """Append a translucent green sphere at the evader's goal."""
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.4, 0., 0.]), np.asarray(goal, dtype=float), np.eye(3).ravel(),
                        np.array([0.15, 0.7, 0.25, 0.45], dtype=np.float32))
    scene.ngeom += 1


def save_formation_paths(positions, path):
    """Save both measured center-of-mass trajectories as a 3D figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    positions = np.asarray(positions)
    fig = Figure(figsize=(9, 4.7), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection='3d')
    for trajectory, color, label in zip(positions.transpose(1, 0, 2), FORMATION_COLORS,
                                        ('Lead', 'Follower')):
        ax.plot(*trajectory.T, color=color, lw=2.2, label=label)
        ax.scatter(*trajectory[0], marker='o', color=color, depthshade=False)
        ax.scatter(*trajectory[-1], marker='s', color=color, depthshade=False)
    span = np.ptp(positions.reshape(-1, 3), axis=0)
    ax.set_box_aspect(np.maximum(span, 1.))
    ax.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)',
           title='Simulated Skydio X2 flight paths')
    ax.view_init(elev=27, azim=-68)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.legend(title='Circle: start · Square: end', loc='upper left', frameon=False)
    fig.savefig(path, dpi=160)


def hud_text(history, step_time):
    t = history['t'][-1] if history.get('t') else 0.0
    lines, vals = ['time'], [f'{t:5.1f} s']
    for i in range(2):
        if history.get('t'):
            h, r, u = (history[k][i][-1] for k in ('height', 'ref', 'cmd'))
            lines.append(f'drone {i}  z / ref / u')
            vals.append(f'{h:4.2f} / {r:4.2f} m / {u:+5.2f}')
    return '\n'.join(lines), '\n'.join(vals)


def mirror_display(plant):
    """MuJoCo scene to draw `plant` in: the plant itself if it is MuJoCo-based,
    otherwise the simple two-drone scene posed from the plant's observed heights."""
    if hasattr(plant, 'model') and hasattr(plant, 'data'):
        return plant
    from deprecated.simulators.mujoco_vertical import MujocoVertical
    display = MujocoVertical()
    display.show_heights([s.height for s in plant.observe()])
    return display


def live_viewer(plant, run, reference, history):
    """Run the experiment inside MuJoCo's passive viewer at real-time speed.

    Non-MuJoCo plants (e.g. RotorPy) are mirrored into the MuJoCo scene."""
    import mujoco
    import mujoco.viewer
    from deprecated.simulators.mujoco_vertical import COLORS, LANE_X

    step = [0]
    display = mirror_display(plant)
    with mujoco.viewer.launch_passive(display.model, display.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        setup_camera(viewer.cam)

        def refresh():
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                draw_trails(viewer.user_scn, history, LANE_X, COLORS)
            left, right = hud_text(history, plant.dt)
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            viewer.sync()

        def on_step():
            if not viewer.is_running():
                return False
            step[0] += 1
            t = step[0] * plant.dt
            if display is not plant:
                display.show_heights([s.height for s in plant.observe()])
            display.set_targets([reference(i, t + plant.dt) for i in range(2)])
            refresh()
            wallclock.sleep(plant.dt)

        display.set_targets([reference(i, 0.0) for i in range(2)])
        result = run(plant, on_step=on_step, history=history)
        print('Run finished; close the viewer window to exit.')
        while viewer.is_running():
            viewer.sync()
            wallclock.sleep(0.05)
    return result


def snapshot(plant, history, path, reference=None, width=1600, height=1000):
    """Offscreen render of the plant's current state (with trails) to a PNG."""
    import mujoco
    from matplotlib import image
    from deprecated.simulators.mujoco_vertical import COLORS, LANE_X

    display = mirror_display(plant)
    if reference is not None and history.get('t'):
        display.set_targets([reference(i, history['t'][-1]) for i in range(2)])
    cam = mujoco.MjvCamera()
    setup_camera(cam)
    with mujoco.Renderer(display.model, height=height, width=width) as r:
        r.update_scene(display.data, camera=cam)
        draw_trails(r.scene, history, LANE_X, COLORS)
        image.imsave(path, r.render())


# ---------------------------------------------------------------- 2D plots

def plot(history, backend, limit=1.5, save=None):
    import matplotlib.pyplot as plt

    t = np.asarray(history['t'])
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.6,
        'axes.titleweight': 'bold', 'axes.titlesize': 11,
        'axes.labelcolor': '#333', 'xtick.color': '#555', 'ytick.color': '#555',
        'legend.frameon': False,
    })
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7.5),
                             gridspec_kw={'height_ratios': [2.2, 1, 1]})
    ax_h, ax_e, ax_u = axes

    for i, c in enumerate(COLORS_HEX):
        h = np.asarray(history['height'][i])
        r = np.asarray(history['ref'][i])
        u = np.asarray(history['cmd'][i])
        e = h - r
        rmse = np.sqrt(np.mean(e**2))
        ax_h.plot(t, r, color=c, lw=1.3, ls=(0, (4, 3)), alpha=0.7)
        ax_h.plot(t, h, color=c, lw=2.2, label=f'Drone {i}')
        ax_h.fill_between(t, h, r, color=c, alpha=0.12, lw=0)
        ax_e.plot(t, e, color=c, lw=1.6, label=f'Drone {i}  RMSE {rmse:.3f} m')
        ax_u.step(t, u, where='post', color=c, lw=1.6)

    ax_h.plot([], [], color='#666', lw=1.3, ls=(0, (4, 3)), label='reference')
    ax_h.set_ylabel('altitude [m]')
    ax_h.set_title(f'Two-drone altitude MPC  ·  {backend} backend', loc='left')
    ax_h.legend(loc='lower right', ncol=3)

    ax_e.axhline(0, color='#888', lw=0.8)
    ax_e.set_ylabel('error [m]')
    ax_e.legend(loc='lower right', ncol=2)

    for s in (-1, 1):
        ax_u.axhline(s * limit, color='#c0392b', lw=1, ls=':', alpha=0.8)
    ax_u.axhspan(-limit, limit, color='#2ecc71', alpha=0.05, lw=0)
    ax_u.text(t[-1], limit, f' ±{limit} m/s² limit', va='bottom', ha='right',
              fontsize=8, color='#c0392b')
    ax_u.set_ylim(-1.3 * limit, 1.3 * limit)
    ax_u.set_ylabel('accel cmd [m/s²]')
    ax_u.set_xlabel('time [s]')
    ax_u.set_xlim(t[0], t[-1])

    fig.align_ylabels(axes)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    else:
        plt.show()

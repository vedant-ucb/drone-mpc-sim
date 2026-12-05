"""Two Crazyflie 2.x drones in gym-pybullet-drones (PyBullet rigid bodies).

Uses CtrlAviary with direct RPM commands. Each vertical acceleration command
becomes the same RPM on all four motors:

    thrust per motor = M * (G + a_z) / 4,   rpm = sqrt(thrust / KF)

Equal RPMs give zero roll/pitch/yaw torque, matching the project's ideal
attitude assumption. Choose `physics` to add the package's drag, ground
effect, and downwash models (they act as disturbances for the MPC).
"""
import time as wallclock

import numpy as np

from interfaces import State
from simulators.mujoco_vertical import COLORS, LANE_X, START_Z


class PyBulletDrones:
    dt = 0.1

    def __init__(self, gui=False, physics='pyb', pyb_freq=240):
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        self.gui = gui
        self.env = CtrlAviary(
            drone_model=DroneModel.CF2X, num_drones=2,
            initial_xyzs=np.array([[LANE_X[i], 0.0, START_Z[i]] for i in range(2)]),
            initial_rpys=np.zeros((2, 3)),
            physics=Physics(physics), pyb_freq=pyb_freq, ctrl_freq=round(1 / self.dt),
            gui=gui, record=False, obstacles=False, user_debug_gui=False)
        self.obs, _ = self.env.reset()
        self._trail_prev = None
        if gui:
            self._setup_gui()

    def observe(self):
        return tuple(State(float(self.obs[i, 2]), float(self.obs[i, 12])) for i in range(2))

    def step(self, accelerations):
        e = self.env
        thrust = e.M * (e.G + np.asarray(accelerations)) / 4.0
        rpm = np.sqrt(np.clip(thrust, 0.0, None) / e.KF)
        self.obs, *_ = e.step(np.repeat(rpm[:, None], 4, axis=1))
        if self.gui:
            self._draw_trails()
            wallclock.sleep(self.dt)  # real-time playback

    def close(self):
        self.env.close()

    # -- GUI decorations (PyBullet debug drawing) ----------------------------
    def _setup_gui(self):
        import pybullet as p
        cid = self.env.CLIENT
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
        p.resetDebugVisualizerCamera(cameraDistance=2.6, cameraYaw=8, cameraPitch=-12,
                                     cameraTargetPosition=[1.0, 0.0, 1.5], physicsClientId=cid)
        for i, x in enumerate(LANE_X):
            p.addUserDebugLine([x, 0.45, 0], [x, 0.45, 3], COLORS[i], 1.5, physicsClientId=cid)
            p.addUserDebugText(f'drone {i}', [x, 0, 2.6], COLORS[i], 1.3, physicsClientId=cid)
        self._ref_ids = [-1, -1]

    def _draw_trails(self):
        import pybullet as p
        cid = self.env.CLIENT
        pos = self.obs[:, :3].copy()
        if self._trail_prev is not None:
            for i in range(2):
                p.addUserDebugLine(self._trail_prev[i], pos[i], COLORS[i], 3,
                                   lifeTime=8.0, physicsClientId=cid)
        self._trail_prev = pos

    def set_targets(self, heights):
        """Draw a reference tick on each lane pole (GUI only)."""
        if not self.gui:
            return
        import pybullet as p
        for i, h in enumerate(heights):
            x = LANE_X[i]
            self._ref_ids[i] = p.addUserDebugLine(
                [x - 0.08, 0.45, h], [x + 0.08, 0.45, h], COLORS[i], 6,
                replaceItemUniqueId=self._ref_ids[i], physicsClientId=self.env.CLIENT)

"""Two MuJoCo Menagerie Skydio X2 quadrotors (full 6-DOF) in the shared scene.

The MPC still plans only vertical acceleration. To honour the project's
"ideal attitude stabilisation, fixed lateral position" assumption on a real
6-DOF vehicle, each drone runs an inner loop at the physics rate (200 Hz):

* lateral hold: PD on x/y lane position -> desired horizontal acceleration
* thrust vector: m * (a_xy, g + a_z) gives the desired body z-axis and the
  collective thrust (projected onto the current body z-axis)
* attitude: SO(3) PD to the desired orientation (yaw held at 0)
* mixer: [T, tau_x, tau_y, tau_z] -> four rotor thrusts, clipped to the
  model's 0..13 N actuator range

The X2's aerodynamic options (air density and viscosity) are kept, so the
vehicle sees fluid drag that the MPC treats as a disturbance.
"""
from pathlib import Path

import mujoco
import numpy as np

from interfaces import State
from simulators.mujoco_vertical import LANE_X, START_Z, scene_xml

X2_XML = (Path(__file__).resolve().parent.parent / 'third_party' / 'mujoco_menagerie'
          / 'skydio_x2' / 'x2.xml')
G = 9.81


def _vee(m):
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


class SkydioX2:
    dt = 0.1

    # Inner-loop gains (angular / linear acceleration per unit error).
    KP_ATT, KD_ATT = 120.0, 22.0
    KP_XY, KD_XY = 4.0, 4.0
    MAX_TILT = np.radians(20)

    def __init__(self):
        if not X2_XML.exists():
            raise FileNotFoundError(
                f'{X2_XML} not found. Run: git submodule update --init --depth 1 '
                'third_party/mujoco_menagerie')
        spec = mujoco.MjSpec.from_string(scene_xml(drones=False))
        spec.option.timestep = 0.005
        spec.option.density = 1.225      # from x2.xml: enables fluid drag
        spec.option.viscosity = 1.8e-5
        for i in range(2):
            child = mujoco.MjSpec.from_file(str(X2_XML))
            child.option.timestep = spec.option.timestep  # avoid attach-conflict warning
            # x2 body origin sits 0.1 m above its frame; place it at START_Z.
            frame = spec.worldbody.add_frame(pos=[LANE_X[i], 0.0, START_Z[i] - 0.1])
            spec.attach(child, prefix=f'd{i}_', frame=frame)
        # Drop the copied "hover" keyframes; they only describe one drone.
        for key in list(spec.keys):
            spec.delete(key)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.nsub = round(self.dt / self.model.opt.timestep)

        self.body, self.qpos, self.qvel, self.act = [], [], [], []
        for i in range(2):
            b = self.model.body(f'd{i}_x2')
            j = self.model.joint(b.jntadr[0])
            self.body.append(b.id)
            self.qpos.append(j.qposadr[0])
            self.qvel.append(j.dofadr[0])
            self.act.append([self.model.actuator(f'd{i}_thrust{k}').id for k in range(1, 5)])
        self.mass = self.model.body_subtreemass[self.body[0]]
        # Full inertia tensor in body axes (MuJoCo stores principal values + frame).
        Rq = np.empty(9)
        mujoco.mju_quat2Mat(Rq, self.model.body_iquat[self.body[0]])
        Rq = Rq.reshape(3, 3)
        self.inertia = Rq @ np.diag(self.model.body_inertia[self.body[0]]) @ Rq.T
        self.home_xy = [self.data.qpos[a:a + 2].copy() for a in self.qpos]
        self.mixer_inv = np.linalg.inv(self._mixer(0))
        self.thrust_max = self.model.actuator_ctrlrange[self.act[0][0], 1]

        mujoco.mj_forward(self.model, self.data)
        self.az_cmd = np.zeros(2)
        self._from_scene_targets()

    # -- MuJoCo model helpers ------------------------------------------------
    def _mixer(self, i):
        """Map rotor thrusts f -> [T, tau_x, tau_y, tau_z] about the body CoM."""
        com = self.model.body_ipos[self.body[i]]
        rows = []
        for a in self.act[i]:
            site = self.model.actuator_trnid[a, 0]
            px, py, _ = self.model.site_pos[site] - com
            yaw = self.model.actuator_gear[a, 5]
            rows.append([1.0, py, -px, yaw])
        return np.array(rows).T

    def _from_scene_targets(self):
        self.mocap = [self.model.body(f'target{i}').mocapid[0] for i in range(2)]

    # -- Simulator contract --------------------------------------------------
    def observe(self):
        return tuple(State(float(self.data.qpos[self.qpos[i] + 2]),
                           float(self.data.qvel[self.qvel[i] + 2])) for i in range(2))

    def step(self, accelerations):
        self.az_cmd[:] = accelerations
        for _ in range(self.nsub):
            for i in range(2):
                self.data.ctrl[self.act[i]] = self._inner_loop(i)
            mujoco.mj_step(self.model, self.data)

    def _inner_loop(self, i):
        q = self.data.qpos[self.qpos[i]:self.qpos[i] + 7]
        v = self.data.qvel[self.qvel[i]:self.qvel[i] + 6]
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, q[3:])
        R = R.reshape(3, 3)

        a_xy = -self.KP_XY * (q[:2] - self.home_xy[i]) - self.KD_XY * v[:2]
        a_xy = np.clip(a_xy, -G * np.tan(self.MAX_TILT), G * np.tan(self.MAX_TILT))
        F = self.mass * np.array([*a_xy, G + self.az_cmd[i]])

        b3 = F / np.linalg.norm(F)
        b2 = np.cross(b3, [1.0, 0.0, 0.0])
        b2 /= np.linalg.norm(b2)
        R_des = np.column_stack([np.cross(b2, b3), b2, b3])

        e_R = 0.5 * _vee(R_des.T @ R - R.T @ R_des)
        w = v[3:]  # free joint angular velocity is in the body frame
        tau = self.inertia @ (-self.KP_ATT * e_R - self.KD_ATT * w) + np.cross(w, self.inertia @ w)
        thrust = F @ R[:, 2]
        return np.clip(self.mixer_inv @ np.array([thrust, *tau]), 0.0, self.thrust_max)

    # -- Visualization hooks (same as MujocoVertical) ------------------------
    def set_targets(self, heights):
        for i, h in enumerate(heights):
            self.data.mocap_pos[self.mocap[i]] = (LANE_X[i], 0.0, h)
        mujoco.mj_kinematics(self.model, self.data)

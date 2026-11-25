"""MuJoCo altitude-only plant with two unit masses on vertical slide joints."""
import mujoco
import numpy as np
from interfaces import State


class MujocoVertical:
    dt = 0.1

    def __init__(self):
        bodies = ''.join(f'<body pos="{i*2} 0 {1+0.4*i}"><joint type="slide" '
                         f'axis="0 0 1" damping="0.12"/><geom type="sphere" '
                         f'size="0.08" mass="1"/></body>' for i in range(2))
        self.model = mujoco.MjModel.from_xml_string(
            f'<mujoco><option timestep="0.005" gravity="0 0 -9.81"/>'
            f'<worldbody>{bodies}</worldbody></mujoco>')
        self.data = mujoco.MjData(self.model)

    def observe(self):
        return tuple(State(float(self.model.body_pos[i+1, 2] + self.data.qpos[i]),
                           float(self.data.qvel[i])) for i in range(2))

    def step(self, accelerations):
        # Convert net acceleration into upward force including hover compensation.
        self.data.qfrc_applied[:] = self.model.body_mass[1:] * (
            9.81 + np.asarray(accelerations))
        mujoco.mj_step(self.model, self.data, nstep=20)

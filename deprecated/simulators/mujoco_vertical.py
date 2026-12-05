"""MuJoCo altitude-only plant with two unit masses on vertical slide joints.

Physics: each drone is one body with mass 1 kg on a damped vertical slide
joint. Everything else in the scene (arms, rotors, floor, lane poles, target
rings) is visual-only: zero mass and collisions disabled, so it does not
change the dynamics.
"""
import mujoco
import numpy as np
from interfaces import State

LANE_X = (0.0, 2.0)
START_Z = (1.0, 1.4)
COLORS = ((0.20, 0.50, 0.95), (0.98, 0.55, 0.15))  # drone 0 blue, drone 1 orange

# Visual geoms: no mass, no contacts.
_VIS = 'mass="0" contype="0" conaffinity="0"'


def _rgba(c, a=1.0):
    return f'{c[0]} {c[1]} {c[2]} {a}'


def _drone(i):
    c = COLORS[i]
    arm = 0.17  # rotor offset along each diagonal
    rotors = ''.join(
        f'<geom type="cylinder" pos="{sx*arm} {sy*arm} 0.035" size="0.075 0.003" '
        f'rgba="{_rgba(c, 0.35)}" {_VIS}/>'
        f'<geom type="cylinder" pos="{sx*arm} {sy*arm} 0.018" size="0.016 0.018" '
        f'material="motor" {_VIS}/>'
        for sx in (-1, 1) for sy in (-1, 1))
    return (
        f'<body name="drone{i}" pos="{LANE_X[i]} 0 {START_Z[i]}">'
        f'<joint name="lift{i}" type="slide" axis="0 0 1" damping="0.12"/>'
        # The one physical geom: carries the 1 kg mass.
        f'<geom type="box" size="0.06 0.06 0.025" mass="1" rgba="{_rgba(c)}" '
        f'contype="0" conaffinity="0"/>'
        f'<geom type="box" pos="0 0 0.03" size="0.035 0.035 0.008" material="motor" {_VIS}/>'
        f'<geom type="capsule" fromto="{-arm} {-arm} 0 {arm} {arm} 0" size="0.011" '
        f'material="frame" {_VIS}/>'
        f'<geom type="capsule" fromto="{-arm} {arm} 0 {arm} {-arm} 0" size="0.011" '
        f'material="frame" {_VIS}/>'
        f'{rotors}'
        # Landing legs.
        f'<geom type="capsule" fromto="0.05 0.05 -0.02 0.07 0.07 -0.08" size="0.006" material="frame" {_VIS}/>'
        f'<geom type="capsule" fromto="-0.05 -0.05 -0.02 -0.07 -0.07 -0.08" size="0.006" material="frame" {_VIS}/>'
        f'<geom type="capsule" fromto="0.05 -0.05 -0.02 0.07 -0.07 -0.08" size="0.006" material="frame" {_VIS}/>'
        f'<geom type="capsule" fromto="-0.05 0.05 -0.02 -0.07 0.07 -0.08" size="0.006" material="frame" {_VIS}/>'
        f'</body>')


def _lane(i):
    c = COLORS[i]
    x = LANE_X[i]
    # Faint vertical guide pole plus a mocap ring that marks the reference altitude.
    return (
        f'<geom type="cylinder" fromto="{x} 0.45 0 {x} 0.45 3" size="0.006" '
        f'rgba="{_rgba(c, 0.35)}" {_VIS}/>'
        f'<body name="target{i}" mocap="true" pos="{x} 0 {START_Z[i]}">'
        # Reference marker: a tick on the lane pole plus a thin line to the drone axis.
        f'<geom type="box" pos="0 0.45 0" size="0.06 0.012 0.012" rgba="{_rgba(c, 0.95)}" {_VIS}/>'
        f'<geom type="box" pos="0 0.225 0" size="0.003 0.225 0.003" rgba="{_rgba(c, 0.5)}" {_VIS}/>'
        f'</body>')


def scene_xml(drones=True):
    """Shared scene (sky, floor, light, lane poles, reference markers).

    drones=False leaves out the simple slide-joint drones so other vehicle
    models (e.g. the Menagerie Skydio X2) can be attached instead.
    """
    bodies = _drone(0) + _drone(1) if drones else ''
    return f'''
<mujoco model="two_drone_altitude">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1600" offheight="1000"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.35 0.35 0.38" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <map znear="0.01"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.68 0.85"
             rgb2="0.08 0.10 0.16" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.16 0.18 0.22"
             rgb2="0.20 0.22 0.27" mark="edge" markrgb="0.32 0.35 0.42"
             width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="60 60" reflectance="0.15"/>
    <material name="frame" rgba="0.12 0.12 0.14 1" specular="0.6" shininess="0.6"/>
    <material name="motor" rgba="0.55 0.57 0.62 1" specular="0.9" shininess="0.9"/>
  </asset>
  <worldbody>
    <light pos="1 -1 6" dir="0 0.15 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <geom name="floor" type="plane" size="30 30 0.1" material="floor" {_VIS}/>
    {bodies}
    {_lane(0)}{_lane(1)}
  </worldbody>
</mujoco>'''


MJCF = scene_xml()


class MujocoVertical:
    dt = 0.1

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.body = [self.model.body(f'drone{i}').id for i in range(2)]
        self.qadr = [self.model.joint(f'lift{i}').qposadr[0] for i in range(2)]
        self.mocap = [self.model.body(f'target{i}').mocapid[0] for i in range(2)]
        self.mass = self.model.body_mass[self.body]
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        return tuple(State(float(self.model.body_pos[self.body[i], 2] + self.data.qpos[self.qadr[i]]),
                           float(self.data.qvel[self.model.joint(f'lift{i}').dofadr[0]]))
                     for i in range(2))

    def step(self, accelerations):
        # Convert net acceleration into upward force including hover compensation.
        self.data.qfrc_applied[:] = self.mass * (9.81 + np.asarray(accelerations))
        mujoco.mj_step(self.model, self.data, nstep=20)

    def set_targets(self, heights):
        """Move the reference markers on the lane poles (visual only)."""
        for i, h in enumerate(heights):
            self.data.mocap_pos[self.mocap[i]] = (LANE_X[i], 0.0, h)
        # Recompute body poses for rendering only; does not touch qpos/qvel.
        mujoco.mj_kinematics(self.model, self.data)

    def show_heights(self, heights):
        """Pose the drones kinematically (used to mirror another simulator)."""
        for i, h in enumerate(heights):
            self.data.qpos[self.qadr[i]] = h - self.model.body_pos[self.body[i], 2]
        mujoco.mj_kinematics(self.model, self.data)

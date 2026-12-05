"""One or two open-loop Skydio X2 vehicles using the Menagerie MJCF."""
from pathlib import Path

import mujoco
import numpy as np


X2_SCENE = (Path(__file__).resolve().parents[1] / 'third_party' / 'mujoco_menagerie'
            / 'skydio_x2' / 'scene.xml')
THRUST_NAMES = tuple(f'thrust{i}' for i in range(1, 5))


def _rotation(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def _require_scene():
    if not X2_SCENE.is_file():
        raise FileNotFoundError(
            'Skydio X2 scene missing. Run: git submodule update --init --depth 1 '
            'third_party/mujoco_menagerie'
        )


class _SkydioVehicle:
    """Apply four thrusts in newtons, ordered by the MJCF actuator names.

    The MJCF supplies the rotor positions, reaction torques and rigid-body
    dynamics. There is no mixer, attitude hold, or MPC in this interface.
    """

    def __init__(self, model, data, prefix, hover_thrusts):
        self.model, self.data = model, data
        self._actuators = [model.actuator(prefix + name).id for name in THRUST_NAMES]
        self._bounds = model.actuator_ctrlrange[self._actuators]
        self._hover_thrusts = np.asarray(hover_thrusts, dtype=float).copy()
        self.body_id = model.body(prefix + 'x2').id
        joint = model.joint(model.body_jntadr[self.body_id])
        self._qpos_start = int(joint.qposadr[0])
        self._qvel_start = int(joint.dofadr[0])

    @property
    def hover_thrusts(self):
        """Return a copy of the manufacturer model's hover-keyframe thrusts."""
        return self._hover_thrusts.copy()

    @property
    def thrust_bounds(self):
        """Return (minimum, maximum) pairs in actuator order, in newtons."""
        return self._bounds.copy()

    def _place_center_of_mass(self, position):
        p = self._qpos_start
        body_to_world = _rotation(self.data.qpos[p + 3:p + 7])
        self.data.qpos[p:p + 3] = np.asarray(position) - body_to_world @ self.com_offset

    @property
    def com_offset(self):
        """Center of mass relative to the MJCF body origin, in body axes."""
        return self.model.body_ipos[self.body_id].copy()

    def hover_model_parameters(self):
        """Mass, body inertia, thrust allocation, bounds and gravity for MPC."""
        model = self.model
        inertia_axes = _rotation(model.body_iquat[self.body_id])
        inertia = (inertia_axes * model.body_inertia[self.body_id]) @ inertia_axes.T
        allocation = np.zeros((4, 4))
        for column, actuator in enumerate(self._actuators):
            site = model.actuator_trnid[actuator, 0]
            site_to_body = _rotation(model.site_quat[site])
            gear = model.actuator_gear[actuator]
            force = site_to_body @ gear[:3]
            if not np.allclose(force, [0., 0., 1.]):
                raise ValueError(f'{THRUST_NAMES[column]} must apply thrust along body +z')
            arm = model.site_pos[site] - self.com_offset
            torque = np.cross(arm, force) + site_to_body @ gear[3:]
            allocation[:, column] = [force[2], *torque]
        return dict(mass=float(model.body_mass[self.body_id]), inertia=inertia,
                    allocation=allocation, bounds=self.thrust_bounds,
                    gravity=float(-model.opt.gravity[2]))

    def observe(self):
        """Return copied (position, quaternion wxyz, linear and angular velocity).

        Position and linear velocity are in world axes; angular velocity is
        in body axes. Units are metres, m/s and rad/s.
        """
        p = self._qpos_start
        v = self._qvel_start
        return (self.data.qpos[p:p + 3].copy(), self.data.qpos[p + 3:p + 7].copy(),
                self.data.qvel[v:v + 3].copy(), self.data.qvel[v + 3:v + 6].copy())

    def validate_thrusts(self, thrusts):
        values = np.asarray(thrusts, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError(f'Provide four finite thrusts in N, ordered {", ".join(THRUST_NAMES)}')
        for name, value, (low, high) in zip(THRUST_NAMES, values, self._bounds):
            if not low <= value <= high:
                raise ValueError(f'{name} must be in [{low:g}, {high:g}] N (got {value:g})')
        return values

    def _apply_thrusts(self, values):
        self.data.ctrl[self._actuators] = values


def _validate_substeps(substeps):
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError('substeps must be a positive integer')


class SkydioThrustPlant(_SkydioVehicle):
    """Single vehicle, used by the manual simulator."""

    def __init__(self):
        _require_scene()
        model = mujoco.MjModel.from_xml_path(str(X2_SCENE))
        self._hover_key = model.key('hover').id
        super().__init__(model, mujoco.MjData(model), '', model.key_ctrl[self._hover_key])
        self.dt = float(model.opt.timestep)
        self.reset()

    def reset(self, *, com_position=None):
        """Restore the initial hover pose, velocity, commands and sim time."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._hover_key)
        if com_position is not None:
            self._place_center_of_mass(com_position)
        mujoco.mj_forward(self.model, self.data)

    def step(self, thrusts, *, substeps=1):
        """Hold the requested motor thrusts for one or more physics ticks."""
        _validate_substeps(substeps)
        self._apply_thrusts(self.validate_thrusts(thrusts))
        mujoco.mj_step(self.model, self.data, nstep=substeps)


class SkydioPair:
    """Two X2 vehicles with independent actuators in one MuJoCo world."""

    def __init__(self, *, lead_position, follower_position):
        _require_scene()
        spec = mujoco.MjSpec.from_file(str(X2_SCENE))
        hover = list(spec.key('hover').ctrl)
        lead = mujoco.MjSpec.from_file(str(X2_SCENE.with_name('x2.xml')))
        for geom in lead.body('x2').geoms:
            if geom.meshname == 'X2_lowpoly':
                geom.material = ''
                geom.rgba = [1., 0.30, 0.06, 1.]
        spec.attach(lead, prefix='lead_', frame=spec.worldbody.add_frame())
        # The vendor hover keyframes only describe a single vehicle.
        for key in list(spec.keys):
            spec.delete(key)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.lead = _SkydioVehicle(self.model, self.data, 'lead_', hover)
        self.follower = _SkydioVehicle(self.model, self.data, '', hover)
        self.reset(lead_position=lead_position, follower_position=follower_position)

    def reset(self, *, lead_position, follower_position):
        mujoco.mj_resetData(self.model, self.data)
        for vehicle, position in ((self.lead, lead_position), (self.follower, follower_position)):
            vehicle._place_center_of_mass(position)
            vehicle._apply_thrusts(vehicle.hover_thrusts)
        mujoco.mj_forward(self.model, self.data)

    def step(self, lead_thrust, follower_thrust, *, substeps=1):
        """Apply both sets of motor forces before each shared physics step."""
        _validate_substeps(substeps)
        lead = self.lead.validate_thrusts(lead_thrust)
        follower = self.follower.validate_thrusts(follower_thrust)
        self.lead._apply_thrusts(lead)
        self.follower._apply_thrusts(follower)
        mujoco.mj_step(self.model, self.data, nstep=substeps)

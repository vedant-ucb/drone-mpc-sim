# Cooperative two-drone MPC simulation

Two drones follow independent, time-indexed altitude schedules in horizontal lanes 2 m apart. This starter project isolates the vertical control problem. Each vehicle has one translational degree of freedom. It assumes fixed lateral position, ideal attitude stabilization, and exact state measurements.

## Run

Use Python 3.10 or later from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests
```

For the optional MuJoCo backend, install the binary package and run the same experiment.

```sh
python -m pip install mujoco
python demo.py --backend mujoco
```

## Visualize

Plot both drones' altitude against their references, along with the acceleration commands:

```sh
python demo.py --plot                    # simple vertical plant
python demo.py --backend mujoco --plot   # MuJoCo plant
```

Watch the two drones live in the MuJoCo 3D viewer at real-time speed. On macOS the passive viewer must run under `mjpython`, which is installed with the mujoco package:

```sh
mjpython demo.py --backend mujoco --view          # macOS
python demo.py --backend mujoco --view            # Linux/Windows
mjpython demo.py --backend mujoco --view --plot   # viewer, then plots
```

In the viewer, each quadrotor flies in its own colored lane. Its trail scrolls sideways like a strip chart, showing the last 8 s of altitude, and the tick on the lane pole marks the current reference altitude. The top-left overlay shows the time, each drone's altitude and reference, and its acceleration command.

To save PNGs instead of opening windows, which is useful for reports or headless machines, use:

```sh
python demo.py --backend mujoco --snapshot out   # writes out_plot.png and out_scene.png
```

Close the viewer window to exit. To orbit the camera, drag with the left mouse button. To pan, drag with the right button. Scroll to zoom.

## Modules

| File | Role |
| --- | --- |
| interfaces.py | Defines measured vertical position and speed, the planner contract, and the simulator contract. All quantities use SI units with up positive. |
| mpc/altitude.py | Solves a bounded linear least-squares problem at each sample. The prediction uses a vertical double integrator. Its 15-step cost penalizes height error, speed, and acceleration. Each acceleration is bounded to ±1.5 m/s² by default. |
| drone_control/fleet.py | Takes one snapshot of both vehicles, passes each vehicle's reference horizon and state to the planner, then applies both commands in the same simulator step. |
| simulators/vertical.py | Integrates both vertical states with drag at the control rate. |
| simulators/mujoco_vertical.py | Advances two gravity-loaded slide joints with damping in MuJoCo at 200 Hz. The adapter converts net acceleration to force. |
| simulators/skydio_x2.py | Two MuJoCo Menagerie Skydio X2 quadrotors with full 6-DOF dynamics and air drag. A 200 Hz inner loop holds each drone in its lane and keeps it level: SO(3) attitude PD, lateral PD, and a rotor mixer. The MPC's vertical acceleration sets the collective thrust. |
| simulators/rotorpy_plant.py | Two RotorPy multirotors, Hummingbird or Crazyflie, with rotor aerodynamics and motor lag. The adapter commands collective thrust and level attitude through RotorPy's `cmd_ctatt` interface in 5 ms substeps. |
| simulators/pybullet_drones.py | Two gym-pybullet-drones Crazyflie 2.x drones in PyBullet. Each acceleration command becomes the same RPM on all four motors. Optional drag, ground-effect and downwash models are available. |
| visualize.py | MuJoCo viewer (camera, trails, overlay), offscreen snapshots, and matplotlib plots. |
| demo.py | Selects a backend, runs a 20-second trial at 10 Hz, and reports per-drone altitude RMSE and peak command magnitude. |

To use another plant, implement observe() and step() with the signatures in interfaces.py, expose the control interval dt, and pass the instance to demo.run(). The reference generator is a function of vehicle index and time.

## Manual Skydio X2 simulator (no MPC)

`drone_control/skydio.py` runs a single vehicle using the [Skydio-supplied
MuJoCo Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/skydio_x2).
The command is `[thrust1, thrust2, thrust3, thrust4]` in **newtons**, using the
actuator names in the MJCF. MuJoCo applies each rotor's force and reaction
torque and integrates the drone's 6-DOF motion. This is open loop: there is no
velocity-to-thrust controller, attitude hold, or motor RPM/spool-up model.

From the repository root, with your Python environment active:

```sh
git submodule update --init --depth 1 -- third_party/mujoco_menagerie
python -m pip install mujoco
python -m drone_control.manual_skydio --view
python -m drone_control.manual_skydio --thrust 4 3 3 3 --seconds 0.3
```

On macOS, use `mjpython` in place of `python` for `--view`. The viewer starts
at the model's hover keyframe. Focus the viewer, press `1`–`4` to select a
motor, then `=` or `-` to adjust it by 0.25 N. Press `H` to restore hover
thrust without resetting motion, `X` to cut thrust, or `R` to reset the
vehicle to its hover state. Watch the terminal for thrust, position, attitude
and velocity. Models can be driven programmatically with
`SkydioThrustPlant.step(thrusts, substeps=...)` and read with `.observe()`.
This is separate from the existing two-vehicle altitude demo.

## Four-thrust MPC formation with two Skydio X2s

`mpc/four_thrust.py` ports the 12-state notebook's hover-linearized QP.
`drone_control/mpc_skydio.py` runs two full Skydio X2 models in the same
MuJoCo world. The orange lead flies the notebook's prescribed path. The
stock-colored follower receives only the lead's current center-of-mass
position and velocity from MuJoCo ground truth; it does not receive the
lead's planned path or commands. The follower builds its own 3 s reference
by extrapolating that measurement at constant velocity, with a 1.5 m offset
behind the lead along the route's forward axis. Each controller reads its
own simulated state and holds its first four-thrust command for ten MuJoCo
physics steps (0.1 s). Both use the same actuator interface as the manual
simulator: four forces in newtons in
`thrust1` through `thrust4` order, with no RPM conversion.

After the manual simulator setup above, run:

```sh
python -m pip install casadi
python -m drone_control.mpc_skydio
python -m drone_control.mpc_skydio --view
python -m drone_control.mpc_skydio --plot skydio_trajectories.png
```

Use `mjpython` for `--view` on macOS. The viewer draws the measured flight
trails (orange for the lead, blue for the follower). `--plot` saves both
measured 3D paths, with circles at the start and squares at the end. You
can combine `--view` and `--plot`. The report shows the lead's path error,
formation spacing, and thrust ranges for both vehicles. It also
reports deviations from the QP's predicted state limits. The formation
offset is a tracking reference, not a collision-avoidance constraint.
The manual demo and the separate two-vehicle altitude demo are unchanged.

### Fly the lead drone with the keyboard

```sh
python -m drone_control.keyboard_skydio
python -m drone_control.keyboard_skydio --plot keyboard_trajectories.png
```

Focus the MuJoCo viewer. Tap `W`/`S` to move the lead's waypoint along
world ±x, `A`/`D` along world ±y (0.5 m per tap), and `Q`/`E` to
descend/climb (0.25 m per tap). Press `H` to hold the lead's current
position. The MPC flies the lead to each waypoint using the same four
rotors, approaching queued waypoints at a bounded reference speed. If a
keyboard-mode solve fails, the simulator retries with penalized prediction
state limits while keeping motor and collective thrust limits hard. The
terminal reports when recovery is used. The follower still sees only the
lead's measured position and velocity. Close the viewer to finish and
save the plot if requested. On macOS, use `mjpython` in place of `python`
for this viewer.

## Third-party simulators

Three upstream simulators have adapters. Each one runs the same MPC and fleet code through the `Simulator` contract.

| Backend | Upstream | Vehicle | `--view` shows |
| --- | --- | --- | --- |
| `skydio` | MuJoCo Menagerie | Skydio X2, 1.325 kg, 6-DOF | MuJoCo viewer with the X2 mesh |
| `rotorpy` | RotorPy v3.0.0 | Hummingbird (default) or Crazyflie | MuJoCo viewer that mirrors the RotorPy state |
| `pybullet` | gym-pybullet-drones 2.2.0 | Crazyflie 2.x (CF2X) | PyBullet GUI |

### Setup

Run these from the repository root with the venv active.

```sh
git submodule update --init --depth 1 \
    third_party/mujoco_menagerie third_party/rotorpy third_party/gym-pybullet-drones

# Skydio X2 needs only the submodule and the mujoco package.
python -m pip install mujoco

# RotorPy
python -m pip install -e third_party/rotorpy

# gym-pybullet-drones. --no-deps skips torch and stable-baselines3, which only
# its RL environments need. On recent macOS SDKs pybullet's bundled zlib fails
# to compile unless fdopen is predefined.
CFLAGS="-Dfdopen=fdopen" CXXFLAGS="-Dfdopen=fdopen" python -m pip install pybullet
python -m pip install gymnasium transforms3d pillow
python -m pip install --no-deps -e third_party/gym-pybullet-drones
```

### Run

```sh
python demo.py --backend skydio
python demo.py --backend rotorpy --rotorpy-vehicle crazyflie
python demo.py --backend pybullet --pybullet-physics pyb_gnd_drag_dw

mjpython demo.py --backend skydio  --view --plot   # MuJoCo viewer (mjpython on macOS)
mjpython demo.py --backend rotorpy --view          # RotorPy shown in the MuJoCo scene
python   demo.py --backend pybullet --view         # PyBullet's own GUI; plain python

python demo.py --backend skydio --snapshot out     # PNGs, any backend
```

Results with the default settings:

| Backend | RMSE drone 0 / 1 (m) |
| --- | --- |
| vertical | 0.0805 / 0.1173 |
| mujoco | 0.0804 / 0.1172 |
| skydio | 0.0800 / 0.1167 |
| rotorpy (Hummingbird) | 0.0869 / 0.1250 |
| pybullet (`pyb`) | 0.0800 / 0.1167 |
| pybullet (`pyb_gnd_drag_dw`) | 0.0816 / 0.1187 |

RotorPy's motor lag and rotor drag, and PyBullet's aerodynamic effects, are not part of the MPC's double-integrator model. They act as disturbances, which raises the RMSE slightly. `tests/test_backends.py` checks tracking for each installed backend and skips the rest.

## Pinned upstream code

The third_party directory also contains PX4-Autopilot, Gazebo Sim and MuJoCo source as Git submodules. None of these has an adapter. The default demo requires no submodules.

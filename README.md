# Skydio X2 four-thrust simulation

Two Skydio X2 drones fly in one MuJoCo world. The controller in `mpc/four_thrust.py` commands four rotor thrusts in newtons. `drone_control/skydio.py` applies those thrusts to the Skydio model.

Use Python 3.10 or later from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt mujoco casadi
git submodule update --init --depth 1 -- third_party/mujoco_menagerie
```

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

## Four-thrust MPC formation with two Skydio X2s

`mpc/four_thrust.py` ports the 12-state notebook's hover-linearized QP.
`drone_control/mpc_skydio.py` runs two full Skydio X2 models in the same
MuJoCo world. The orange lead flies the notebook's prescribed path. The
stock-colored follower receives only the lead's current center-of-mass
position and velocity from MuJoCo ground truth; it does not receive the
lead's planned path or commands. The follower builds its own 3 s reference
by extrapolating that measurement at constant velocity and aiming for the
lead's current position. Each controller reads its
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

### Fly the lead drone with a PS5 controller

```sh
python -m pip install pygame
python -m drone_control.ps5_skydio
```

Connect the DualSense by USB or Bluetooth before starting. The left stick moves the lead in the horizontal plane, `L2` descends, `R2` climbs, and holding Cross keeps the current position. The same four-thrust MPC flies the lead, and the follower still uses only the lead's measured position and velocity. On macOS, use `mjpython` for this viewer.

### Nonlinear rigid-body MPC

```sh
python -m drone_control.nonlinear_skydio --view
python -m drone_control.nonlinear_skydio --teleop keyboard
python -m drone_control.nonlinear_skydio --teleop ps5
```

This is the same two-Skydio flight, with the same keyboard and PS5 commands. The planner integrates the notebook's nonlinear rigid-body model, so thrust accelerates along the tilted body axis. MuJoCo still simulates both vehicles. The teleop preview is 1.2 s so the two solves keep up with the viewer; the linear scripts keep the 3 s hover-linear plan.

## Earlier altitude demo

`deprecated/` holds the original one-dimensional altitude demo, its simulator adapters, and both interceptor notebooks. The current scripts do not import those files. Viru's 12-state notebook remains there as the source that `mpc/four_thrust.py` was adapted from.

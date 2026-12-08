# Teleoperation and the four-thrust MPC

Two Skydio X2s in MuJoCo. The orange lead follows the keyboard, a PS5 controller, or Viru Gurudath’s path. His notebook stays in `deprecated/` and is not run. Linear flights use `mpc/four_thrust.py`. Nonlinear flights use `mpc/four_thrust_nonlinear.py`.

## Scripts

- `drone_control/keyboard_skydio.py` — keys become a lead waypoint.
- `drone_control/ps5_skydio.py` — left stick and L2/R2 become a lead velocity each step.
- `drone_control/nonlinear_skydio.py` — same flight and controls, rigid-body planner.
- `drone_control/mpc_skydio.py` — both drones, one MPC each; the loop the scripts above call.
- `mpc/four_thrust.py` — 12-state hover quadratic program, four thrusts.
- `mpc/four_thrust_nonlinear.py` — same cost and limits; RK4 on the notebook’s rigid-body model.
- `drone_control/skydio.py` — writes the four thrusts (N) onto the MuJoCo model and reads the state.
- `drone_control/depth_track.py` — RealSense D435 depth noise and the lead track.
- `visualize.py` — live orange and blue trails, and the optional 3D plot.

`drone_control/manual_skydio.py` sets motor thrust directly and skips the MPC.

From `drone-mpc-sim`, with the venv active. Viewer runs on macOS need `mjpython`. PS5 needs `pygame` and a DualSense already connected. `--plot some_name.png` saves both measured paths at the end.

```sh
python -m drone_control.keyboard_skydio
python -m drone_control.ps5_skydio
python -m drone_control.mpc_skydio --view
python -m drone_control.nonlinear_skydio --teleop keyboard
python -m drone_control.nonlinear_skydio --teleop ps5
python -m drone_control.nonlinear_skydio --view
```

Keyboard and PS5 runs open the viewer and stop when it closes. `mpc_skydio --view` flies the notebook path for 22 s with the linear planner. `nonlinear_skydio --view` flies that path with the rigid-body planner.

On macOS, with Input Monitoring allowed for your terminal app (System Settings > Privacy & Security), the keyboard is hold-to-accelerate: arrows or `W`/`A`/`S`/`D` fly, `E` or Right Shift climbs, `Q` or Right Option descends, release brakes, Space brakes at once. It accelerates at 3 m/s² to 3 m/s horizontally (0.75 m/s vertically), the follower's forecast uses the same cap, and the camera sits behind the lead so forward is away from you. Keys are read even when another window has focus.

Without that permission, the keyboard falls back to taps. With the viewer focused: `W`/`S` ±0.5 m in x, `A`/`D` ±0.5 m in y, `Q`/`E` ±0.25 m in z, `H` holds. PS5: stick up is +x, stick left is +y, `L2` descends, `R2` climbs, Cross holds.

## How a step works

Each drone has its own controller. Every 0.1 s it reads the state, plans, and applies the first thrust command. MuJoCo holds that command for ten steps of 0.01 s. A linear plan looks 3 s ahead (30 steps). The nonlinear plan keeps that 0.1 s step and looks 1.2 s ahead: 12 steps, two RK4 substeps each.

The 1.2 s length is a speed choice. The notebook integrates the same rigid-body model for 30 steps with 10 RK4 substeps, and the costs and equations here are unchanged. That longer plan is too slow for two IPOPT solves inside a viewer tick. On this machine a warm solve at 12 steps and 2 substeps took about 0.06 s, so lead plus follower took about 0.12 s, close to the 0.1 s tick. Fifteen steps took about 0.07 s each. Four or five substeps took about 0.10–0.12 s each, which would make the pair run at about half speed. The first solve has no previous plan to start from and takes about 0.5 s. Later solves shift the last plan forward and stay near 0.06 s.

State: world position, world velocity, roll, pitch, yaw, body rates. Input: `thrust1`–`thrust4` in newtons.

The linear prediction is the notebook’s hover model, sampled with a zero-order hold. Thrust enters as the difference from the hover thrust that equals weight and makes zero torque. Position integrates velocity, attitude integrates body rate, drag is −0.10 on each velocity, and a small tilt becomes sideways acceleration through gravity.

The nonlinear prediction integrates the notebook’s 6-DOF model. The four forces still become one total force and a body torque. That force accelerates the drone along its current body +z axis, so the world acceleration depends on roll, pitch, and yaw. Body rates include the gyroscopic term \(\omega \times I\omega\). Drag stays −0.10. MuJoCo is still the vehicle. Keyboard and PS5 commands are the same ones listed above.

Each predicted step costs tracking error (`Q` on the diagonal), thrust away from hover, and change in thrust. The terminal condition is the same kind of cost on the last predicted state, with the heavier diagonal weights `P`: 90, 90, 100 on position, 15, 15, 18 on velocity, 2, 2, 12 on roll, pitch, and yaw, and 0.4, 0.4, 0.6 on the body rates. Nothing forces that state onto the reference, and there is no terminal set. It still has to meet the altitude, attitude, rate, and speed limits below. The rotor limits apply to the thrust commands, so they stop one step before the final state.

Limits on the plan: each rotor 0–13 N; total thrust inside \(m(g \pm 3)\); altitude 0.25–15 m; roll, pitch, yaw within ±20°, ±20°, ±30°; body rates ±200°/s; L1 speed 4 m/s. Attitude and rate references are 0.

The lead’s position and velocity reference depends on the script. The notebook path uses the prescribed curve over the horizon. Keyboard aims straight at the waypoint, capped at 1.5 m/s horizontally and 0.75 m/s vertically. PS5 holds the stick velocity with 1.5 m/s horizontal and 0.75 m/s vertical caps, a ±0.01 deadzone on each left-stick axis, and altitude clipped to the bounds. The follower never receives the lead’s future path or motor commands. It extends its current depth-camera estimate of the lead’s position and velocity in a straight line over its own horizon. In keyboard and PS5 modes, both drones share reference limits of 1.5 m/s horizontally (|vx| + |vy|) and 0.75 m/s vertically (|vz|). The follower applies these limits before extrapolating the lead’s position. The formation gap is 0. `--no-depth` gives the follower the true lead state instead. `--no-lidar` is the same switch.

If a keyboard or PS5 solve fails, that drone is solved again with penalized slack on altitude, attitude, rates, and speed. Rotor limits and the total-thrust limit stay hard. The scripted path has no second solve. A second failure stops the run. The linear solver is OSQP. The nonlinear solver is IPOPT. A failure returns a status instead of dumping the matrix.

## Depth-camera estimate of the lead

The follower’s picture of the lead starts from the simulator’s true position and velocity. An Intel RealSense D435 noise model then shifts that position along the line from the follower to the lead. The field of view is not applied, so a lead beside or behind the follower is still tracked. The noise is Gaussian. Its head-on standard deviation, in meters, uses the distance between the drones in the fit from Ahn, Chae, Noh, Nam, and Hong:

\[
\sigma_z = 0.001 + 0.0007\,z + 0.004\,z^2
\]

That paper also fits a dependence on the incidence angle of a flat wall. The lead is not a wall, so that term is not used. The position error lies along the line of sight. At 2 m it is about 2 cm. At 5 m it is about 10 cm. At 10 m it is about 40 cm. One sample is taken every 0.1 s. The velocity given to the follower stays the true lead velocity.

Each drone’s own MPC still reads its true simulator state. Only the follower’s picture of the lead is this estimate. The end-of-run report gives the RMS position and velocity error of the estimate against the true lead. `--depth-seed N` repeats the same noise. `--lidar-seed` is the same switch.

Ahn, M. S., Chae, H., Noh, D., Nam, H., and Hong, D. Analysis and noise modeling of the Intel RealSense D435 for mobile robots. 16th International Conference on Ubiquitous Robots, pp. 707–711, 2019.

## What this adds to Viru’s controller

The notebook supplies the 12-state model, the 0.1 s sample time, the 30-step horizon, `Q`, `P`, the thrust costs, and the limits. `four_thrust.py` keeps that quadratic program.

- **Plant.** MuJoCo flies the X2. Mass, inertia, rotor layout, yaw-reaction signs, and the 0–13 N limits come from the MJCF. Hover thrust is the four-vector that equals weight and makes zero torque. The notebook’s placeholder mass, inertia, arm length, and 8 N limit are unused at runtime.
- **State.** MuJoCo reports the body origin. Planning uses the center of mass.
- **Two drones.** Lead and follower run the same MPC and the same four-newton command. Orange is only the lead’s mesh.
- **Follower.** Its reference comes from a RealSense D435 estimate of the lead’s current position and velocity, not from the lead’s future path. `--no-depth` uses the true state. The notebook interceptor can see the future target.
- **Teleop.** Keyboard waypoints and PS5 velocity replace the fixed curve for the lead and stay inside the speed caps.
- **Nonlinear planner.** `nonlinear_skydio.py` uses the rigid-body prediction and the 1.2 s horizon, with keyboard and PS5 included.
- **Recovery.** Teleop retries a failed solve with penalized state slack. Thrust limits stay hard. The scripted path does not retry.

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

## Modules

| File | Role |
| --- | --- |
| interfaces.py | Defines measured vertical position and speed, the planner contract, and the simulator contract. All quantities use SI units with up positive. |
| mpc/altitude.py | Solves a bounded linear least-squares problem at each sample. The prediction uses a vertical double integrator. Its 15-step cost penalizes height error, speed, and acceleration. Each acceleration is bounded to ±1.5 m/s² by default. |
| drone_control/fleet.py | Takes one snapshot of both vehicles, passes each vehicle's reference horizon and state to the planner, then applies both commands in the same simulator step. |
| simulators/vertical.py | Integrates both vertical states with drag at the control rate. |
| simulators/mujoco_vertical.py | Advances two gravity-loaded slide joints with damping in MuJoCo at 200 Hz. The adapter converts net acceleration to force. |
| demo.py | Selects a backend, runs a 20-second trial at 10 Hz, and reports per-drone altitude RMSE and peak command magnitude. |

To use another plant, implement observe() and step() with the signatures in interfaces.py, expose the control interval dt, and pass the instance to demo.run(). The reference generator is a function of vehicle index and time.

## Pinned upstream code

The third_party directory contains Git submodules for gym-pybullet-drones, RotorPy, PX4-Autopilot, Gazebo Sim, MuJoCo, and MuJoCo Menagerie. Initialize only the sources you want to inspect, for example:

```sh
git submodule update --init --depth 1 third_party/rotorpy
```

The default demo requires no submodules. The MuJoCo adapter uses its Python package. The other upstream projects are available for follow-up integration and do not yet have runtime adapters.

# These scripts can be used to run and visualize sim
```sh

mjpython demo.py --backend skydio --view --plot
mjpython demo.py --backend rotorpy --view     # RotorPy has no viewer; it's shown in the MuJoCo scene
python   demo.py --backend pybullet --view    # PyBullet's own window; plain python is fine
```


## Interceptor Demo
```sh
cd /Users/vedantagrawal/UCB/Academics/Code/Fall/231EAC/drone-mpc-sim
source .venv/bin/activate

python intercept_demo.py                  # prints the results only
python intercept_demo.py --plot           # prints the results and opens a plot window
python intercept_demo.py --snapshot out   # saves out_intercept.png instead
```


Basic Rules for Implementation:

1. The MPC algorithms must not know the planned trajectories of the other drone. They should get the information about the state of other drone only until the present time and no future. For future states, the MPC algorithm should forecast, or predict states as per suitable historic patterns. The notebooks for MPC, might assume the trajectory planner of the other drone to be availabel but while integrating them to this codebase one must assure that the state information comes from simulation only until the present time.

2. We are using the 4 motor thrust model for kinematics of the drone and the MPC, drone control all must stick to this modelling

Here are the drone control options for the evador drone:
1. Fixed trajectory
2. Teleoped
3. Just MPC
4. GameTheoretic MPC

Whereas the follower drone could also have the following control modes:
1. Simple Position Control that makes the drone follow or point to the current drone position.
2. MPC Based Control
3. Game Theoretic MPC

# These scripts can be used to run and visualize sim
```sh

mjpython demo.py --backend skydio --view --plot
mjpython demo.py --backend rotorpy --view     # RotorPy has no viewer; it's shown in the MuJoCo scene
python   demo.py --backend pybullet --view    # PyBullet's own window; plain python is fine
```
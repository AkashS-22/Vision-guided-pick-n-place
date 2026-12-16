# Vision-Guided Pick and Place (PyBullet + OpenCV)

A simulated Franka Panda arm that finds colored cubes with a camera and sorts them into a bin.

## How it works
1. ArUco markers calibrate the camera (pixel to table position)
2. Height correction fixes the parallax error for tall objects
3. OpenCV finds each cube's position and rotation
4. The arm picks each cube and places it in the bin

## Run
pip install -r requirements.txt
python main.py

## Results
Detection error: under 0.5 mm (simulation)
Full 50-run test (5 cubes per run, seed 0-49, headless): 250/250 cubes placed in the bin (100%), 0 fallback grasps, detection error 0.20 mm average / 0.94 mm max, about 1.4 s per cube (simulation speed). Run it with `python test_runs.py`; results are in `results.csv` and `runs.csv`.
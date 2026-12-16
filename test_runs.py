import csv
import os
import random
import sys
import time
import traceback

os.environ["VISION_HEADLESS"] = "1"  # no GUI: must be set before importing scene

import numpy as np
import pybullet as p

import scene
import pick
import vision

N_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
N_CUBES = 5
SEED = 0  # run i uses seed SEED + i, so any single run can be repeated


def in_bin(x, y):
    lo, hi = p.getAABB(scene.bin_id)
    return lo[0] < x < hi[0] and lo[1] < y < hi[1]


def true_xy():
    """True table position of every cube, by color."""
    return {n: p.getBasePositionAndOrientation(c)[0][:2] for n, c in scene.cubes}


def cubes_in_bin():
    return sum(in_bin(*xy) for xy in true_xy().values())


def one_run(seed):
    random.seed(seed)
    scene.spawn_cubes(N_CUBES)  # fresh random cubes
    pick.reset()
    pick.step(120)  # let the cubes settle

    # calibrate once, then detect before touching anything
    H = vision.calibrate(scene.get_image())
    found = vision.find_cubes(scene.get_image(), H)
    truth = true_xy()
    errors = [1000 * np.hypot(c["x"] - truth[c["color"]][0], c["y"] - truth[c["color"]][1])
              for c in found if c["color"] in truth]
    rec = {"detected": len(found), "det_err_mean_mm": np.mean(errors) if errors else np.nan,
           "det_err_max_mm": max(errors) if errors else np.nan,
           "grasp": 0, "constraint": 0, "failed": 0}
    run_state["rec"] = rec  # so a crash still keeps what we measured so far

    # pick one at a time, re-detecting before each pick (as main.py does)
    for _ in range(2 * N_CUBES):
        cubes = [c for c in vision.find_cubes(scene.get_image(), H) if not in_bin(c["x"], c["y"])]
        if not cubes:
            break
        c = cubes[0]
        rec[pick.pick_and_place(c["x"], c["y"], c["angle"])] += 1
    return rec


run_state = {}

if __name__ == "__main__":
    rows = []
    for i in range(N_RUNS):
        t0 = time.time()
        run_state.clear()
        crash = ""
        try:
            rec = one_run(SEED + i)
        except Exception:
            crash = traceback.format_exc().strip().splitlines()[-1]  # log it and carry on
            rec = run_state.get("rec", {"detected": 0, "det_err_mean_mm": np.nan,
                                        "det_err_max_mm": np.nan, "grasp": 0, "constraint": 0,
                                        "failed": 0})
        rec.update(run=i, seed=SEED + i, crashed=bool(crash), crash=crash,
                   in_bin=cubes_in_bin(), time_s=time.time() - t0)
        rows.append(rec)
        print(f"run {i + 1:2d}/{N_RUNS}: detected {rec['detected']}/{N_CUBES}, "
              f"in bin {rec['in_bin']}/{N_CUBES}, grasp {rec['grasp']}, "
              f"fallback {rec['constraint']}, failed {rec['failed']}, "
              f"{rec['time_s']:.0f} s" + (f"  CRASH: {crash}" if crash else ""), flush=True)

    # per-run details
    fields = ["run", "seed", "detected", "in_bin", "det_err_mean_mm", "det_err_max_mm",
              "grasp", "constraint", "failed", "time_s", "crashed", "crash"]
    with open("runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                     if k in fields} for r in rows)

    # summary
    total = N_RUNS * N_CUBES
    placed = sum(r["in_bin"] for r in rows)
    errs_mean = np.nanmean([r["det_err_mean_mm"] for r in rows])
    errs_max = np.nanmax([r["det_err_max_mm"] for r in rows])
    summary = {
        "runs": N_RUNS,
        "crashed_runs": sum(r["crashed"] for r in rows),
        "cubes_total": total,
        "cubes_detected": sum(r["detected"] for r in rows),
        "cubes_in_bin": placed,
        "pick_success_rate_pct": round(100 * placed / total, 1),
        "avg_detection_error_mm": round(float(errs_mean), 3),
        "max_detection_error_mm": round(float(errs_max), 3),
        "fallback_grasps": sum(r["constraint"] for r in rows),
        "finger_grasps": sum(r["grasp"] for r in rows),
        "avg_time_per_cube_s": round(sum(r["time_s"] for r in rows) / total, 2),
    }
    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(summary.keys())
        w.writerow(summary.values())

    print("\n===== summary =====")
    for k, v in summary.items():
        print(f"{k:24s} {v}")

import sys

import cv2
import pybullet as p

import scene
import pick
import vision


def in_bin(c):
    """True if a detected cube is already inside the bin."""
    lo, hi = p.getAABB(scene.bin_id)
    return lo[0] < c["x"] < hi[0] and lo[1] < c["y"] < hi[1]


def show(image, cubes):
    cv2.imshow("camera", vision.draw_cubes(image, cubes))
    cv2.waitKey(1)


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 99  # e.g. "python main.py 1" picks one cube

    pick.step(120)  # let the cubes settle
    H = vision.calibrate(scene.get_image())  # markers don't move, so calibrate once

    results = []
    for _ in range(min(limit, 2 * len(scene.cubes))):  # cap attempts so a failure can't loop forever
        # re-detect before every pick, in case a cube got nudged
        image = scene.get_image()
        cubes = [c for c in vision.find_cubes(image, H) if not in_bin(c)]
        show(image, cubes)
        if not cubes:
            break
        c = cubes[0]
        print(f"picking {c['color']} at x={100 * c['x']:.1f} cm, y={100 * c['y']:.1f} cm, "
              f"angle={c['angle']:.1f} deg ...", end=" ", flush=True)
        r = pick.pick_and_place(c["x"], c["y"], c["angle"])
        print(r)
        if r == "constraint":
            print("  NOTE: the fingers did not hold it, so it was attached with a constraint")
        results.append((c["color"], r))
    if len(results) >= limit:
        print(f"stopped after {limit} pick(s), as asked")

    image = scene.get_image()
    show(image, [c for c in vision.find_cubes(image, H) if not in_bin(c)])
    print("done:", results)
    print("press any key in the camera window to quit")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

import random

import cv2
import numpy as np
import pybullet as p

import scene
import pick
import vision

FPS = 30
STEPS_PER_FRAME = 240 // FPS  # the simulation runs at 240 Hz
SEED = 3  # fixed so the video can be recreated
N_CUBES = 5
pick.SPEED = 0.95  # a touch slower than the test runs (much slower will not fit in 60 s)
pick.REALTIME = False  # don't wait for real time while recording
OUT = "demo.mp4"
IDLE_EVERY = 6  # while the arm is standing still, show only every 6th frame (time-lapse)

# hide PyBullet's debug panels (the GUI renderer is much faster than the software one)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

# ---------- scene ----------
random.seed(SEED)
scene.spawn_cubes(N_CUBES)
pick.reset()
pick.step(120)  # let the cubes settle
H = vision.calibrate(scene.get_image())

# side view camera, looking across the table at the arm
SIDE_VIEW = p.computeViewMatrix([0.4, -1.15, 1.0], [0.4, 0, 0.8], [0, 0, 1])
SIDE_PROJ = p.computeProjectionMatrixFOV(60, scene.W / scene.H, 0.1, 5)

# bin outline in top-down pixels: detections inside it count as "sorted" and are not drawn
lo, hi = p.getAABB(scene.bin_id)
corners = [vision.project([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
BIN_PX = (min(c[0] for c in corners) - 5, min(c[1] for c in corners) - 5,
          max(c[0] for c in corners) + 5, max(c[1] for c in corners) + 5)

state = {"step": "detecting", "sorted": 0, "tick": 0, "idle": 0, "frames": 0, "tracks": {}}
writer = None


def side_image():
    _, _, rgb, _, _ = p.getCameraImage(scene.W, scene.H, SIDE_VIEW, SIDE_PROJ)
    rgb = np.reshape(rgb, (scene.H, scene.W, 4))[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def count_sorted():
    lo, hi = p.getAABB(scene.bin_id)
    n = 0
    for _, cid in scene.cubes:
        x, y, _ = p.getBasePositionAndOrientation(cid)[0]
        n += lo[0] < x < hi[0] and lo[1] < y < hi[1]
    return n


def set_status(text):
    state["step"] = text
    if text in ("returning", "detecting"):  # the cube has just been released
        state["sorted"] = count_sorted()


def text(img, s, org, scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def detections(image):
    """Live detection, keeping a cube's box for a few frames if the gripper hides it."""
    tracks = state["tracks"]
    for color in list(tracks):
        tracks[color][1] -= 1
    for c in vision.find_cubes(image, H):
        cx, cy = c["box"].mean(axis=0)
        if BIN_PX[0] < cx < BIN_PX[2] and BIN_PX[1] < cy < BIN_PX[3]:
            tracks.pop(c["color"], None)  # in the bin: already sorted
        else:
            tracks[c["color"]] = [c, 8]
    for color in [k for k, v in tracks.items() if v[1] <= 0]:
        del tracks[color]
    return [v[0] for v in tracks.values()]


def capture():
    """Render one video frame: top-down with detections | side view, plus overlay."""
    top = scene.get_image()
    left = vision.draw_cubes(top, detections(top), coords=False)
    frame = np.hstack([left, side_image()])
    text(frame, "Top-down camera", (10, 28), 0.6)
    text(frame, "Side view", (scene.W + 10, 28), 0.6)
    text(frame, f"Step: {state['step']}", (10, scene.H - 15))
    s = f"{state['sorted']}/{N_CUBES} sorted"
    text(frame, s, (2 * scene.W - 190, scene.H - 15))

    global writer
    if writer is None:
        for codec in ("avc1", "mp4v"):  # H.264 plays everywhere; fall back if not available
            writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*codec), FPS, frame.shape[1::-1])
            if writer.isOpened():
                break
    writer.write(frame)
    state["frames"] += 1


# record a frame every few simulation steps, whatever is stepping the simulation
_step = pick.step


def moving():
    """True while the arm or fingers are moving."""
    return any(abs(p.getJointState(scene.panda, j)[1]) > 0.02 for j in pick.ARM + pick.FINGERS)


def recording_step(n=1):
    for _ in range(n):
        _step(1)
        state["tick"] += 1
        if state["tick"] % STEPS_PER_FRAME == 0:
            # standing still: only keep every IDLE_EVERY-th frame
            state["idle"] = 0 if moving() else state["idle"] + 1
            if state["idle"] % IDLE_EVERY == 0:
                capture()


def main():
    for _ in range(2 * N_CUBES):  # cap attempts so a failure can't loop forever
        set_status("detecting")
        pick.step(STEPS_PER_FRAME * IDLE_EVERY * 15)  # hold ~0.5 s on the detections
        cubes = [c for c in vision.find_cubes(scene.get_image(), H)
                 if not (BIN_PX[0] < c["box"].mean(axis=0)[0] < BIN_PX[2]
                         and BIN_PX[1] < c["box"].mean(axis=0)[1] < BIN_PX[3])]
        if not cubes:
            break
        c = cubes[0]
        pick.pick_and_place(c["x"], c["y"], c["angle"])
    set_status("done")
    state["sorted"] = count_sorted()
    pick.step(STEPS_PER_FRAME * IDLE_EVERY * 30)  # hold the final frame ~1 s
    writer.release()
    print(f"saved {OUT}: {state['frames'] / FPS:.1f} s, {state['sorted']}/{N_CUBES} sorted")


pick.step = recording_step
pick.on_status = set_status

if __name__ == "__main__":
    main()

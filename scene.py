import os
import random
import tempfile
import time

import cv2
import numpy as np
import pybullet as p
import pybullet_data

# ---------- setup ----------
p.connect(p.DIRECT if os.environ.get("VISION_HEADLESS") else p.GUI)  # no window when headless
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

# ---------- table (top surface at z = TABLE_TOP) ----------
TABLE_TOP = 0.625
table = p.loadURDF("table/table.urdf", [0.5, 0, 0], useFixedBase=True)

# ---------- robot ----------
panda = p.loadURDF("franka_panda/panda.urdf", [0, 0, TABLE_TOP], useFixedBase=True)

# ---------- bin (small tray between the two lower markers, within arm reach) ----------
BIN_POS = [0.5, -0.38]
bin_id = p.loadURDF("tray/traybox.urdf", [*BIN_POS, TABLE_TOP], useFixedBase=True, globalScaling=0.4)

# ---------- ArUco markers at known positions ----------
MARKER_SIZE = 0.08  # outer size incl. white border
MARKER_POS = {  # id -> (x, y) on the table
    0: (0.3, 0.3),
    1: (0.7, 0.3),
    2: (0.3, -0.3),
    3: (0.7, -0.3),
}
aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

for mid, (x, y) in MARKER_POS.items():
    # draw marker image with a white border so it is detectable
    img = cv2.aruco.generateImageMarker(aruco, mid, 200)
    img = cv2.copyMakeBorder(img, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)
    path = os.path.join(tempfile.gettempdir(), f"aruco_{mid}.png")
    cv2.imwrite(path, img)

    # flat textured quad (border included in MARKER_SIZE)
    h = MARKER_SIZE / 2
    vis = p.createVisualShape(
        p.GEOM_MESH,
        vertices=[[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]],
        indices=[0, 1, 2, 0, 2, 3],
        uvs=[[0, 0], [1, 0], [1, 1], [0, 1]],
        normals=[[0, 0, 1]] * 4,
    )
    body = p.createMultiBody(0, -1, vis, [x, y, TABLE_TOP + 0.001])
    p.changeVisualShape(body, -1, textureUniqueId=p.loadTexture(path))

# ---------- random colored cubes ----------
COLORS = {
    "red": [1, 0, 0, 1],
    "green": [0, 1, 0, 1],
    "blue": [0, 0, 1, 1],
    "yellow": [1, 1, 0, 1],
    "orange": [1, 0.5, 0, 1],
}
CUBE = 0.025  # half size
cubes = []  # (color name, body id)


def spawn_cubes(n):
    """Remove any old cubes and drop n new ones at random, non-touching spots."""
    for _, cid in cubes:
        p.removeBody(cid)
    cubes.clear()
    placed = []
    for name in random.sample(list(COLORS), n):
        # random spot in camera view and arm reach, away from markers and other cubes
        # (0.09 m apart = at least 2 cm gap, even for cubes turned 45 deg)
        while True:
            x, y = random.uniform(0.4, 0.65), random.uniform(-0.15, 0.15)
            spots = list(MARKER_POS.values()) + placed
            if all(np.hypot(x - a, y - b) > 0.09 for a, b in spots):
                break
        placed.append((x, y))
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE] * 3)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE] * 3, rgbaColor=COLORS[name])
        cid = p.createMultiBody(0.1, col, vis, [x, y, TABLE_TOP + CUBE + 0.002],
                                p.getQuaternionFromEuler([0, 0, random.uniform(0, np.pi)]))
        p.changeDynamics(cid, -1, lateralFriction=1.5)  # grippy cubes
        cubes.append((name, cid))


spawn_cubes(random.randint(4, 5))

# ---------- top-down camera ----------
W, H = 640, 480
CAM_POS = [0.65, 0, 1.4]  # directly above the table
view = p.computeViewMatrix(CAM_POS, [CAM_POS[0], CAM_POS[1], TABLE_TOP], [0, 1, 0])
proj = p.computeProjectionMatrixFOV(60, W / H, 0.05, 3)


def get_image():
    _, _, rgb, _, _ = p.getCameraImage(W, H, view, proj)
    rgb = np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------- main loop ----------
if __name__ == "__main__":
    while p.isConnected():
        p.stepSimulation()
        cv2.imshow("top-down camera", get_image())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(1 / 60)
    cv2.destroyAllWindows()

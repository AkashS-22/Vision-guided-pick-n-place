import cv2
import numpy as np

import scene


def calibrate(image):
    """Detect the 4 ArUco markers and return the pixel -> table (x, y) homography."""
    detector = cv2.aruco.ArucoDetector(scene.aruco)
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None or len(ids) < 4:
        raise RuntimeError("need all 4 markers, found %s" % (0 if ids is None else len(ids)))

    pixels, world = [], []
    for c, mid in zip(corners, ids.ravel()):
        if int(mid) in scene.MARKER_POS:
            pixels.append(c[0].mean(axis=0))  # marker center in pixels
            world.append(scene.MARKER_POS[int(mid)])  # known position in metres
    H, _ = cv2.findHomography(np.array(pixels, np.float32), np.array(world, np.float32))
    return H


def pixel_to_world(H, u, v, height=0.0):
    """Convert a pixel (u, v) to table x, y in metres.
    height = metres above the table of the point seen at that pixel."""
    x, y, w = H @ np.array([u, v, 1.0])
    x, y = x / w, y / w  # where the ray meets the table plane
    # a point at `height` lies on the same camera ray, so it is closer to the
    # camera axis by the ratio of the remaining distances
    cx, cy, cz = scene.CAM_POS
    k = (cz - scene.TABLE_TOP - height) / (cz - scene.TABLE_TOP)
    return cx + (x - cx) * k, cy + (y - cy) * k


# HSV ranges (OpenCV: H 0-179). Red wraps around, so it has two ranges.
COLOR_RANGES = {
    "red": [((0, 150, 60), (6, 255, 255)), ((172, 150, 60), (179, 255, 255))],
    "orange": [((7, 150, 60), (20, 255, 255))],
    "yellow": [((24, 150, 60), (36, 255, 255))],
    "green": [((40, 150, 60), (85, 255, 255))],
    "blue": [((100, 150, 60), (130, 255, 255))],
}
TOP_HEIGHT = 2 * scene.CUBE  # cube top face height above the table
MIN_AREA = 150  # ignore tiny blobs (pixels)
TOP_FRACTION = 0.9  # top face = pixels this bright (vs the blob's brightest)


def find_cubes(image, H):
    """Return [{color, x, y, angle}] for each cube; x, y in metres, angle in degrees."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cubes = []
    for color, ranges in COLOR_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_AREA:
                continue
            # keep only the bright top face: side faces are darker than the top
            blob = np.zeros_like(mask)
            cv2.drawContours(blob, [cnt], -1, 255, -1)
            v_chan = hsv[:, :, 2]
            top_v = np.percentile(v_chan[blob > 0], 95)
            top = ((v_chan >= TOP_FRACTION * top_v) & (blob > 0)).astype(np.uint8) * 255
            top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            tops, _ = cv2.findContours(top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not tops:
                continue
            rect = cv2.minAreaRect(max(tops, key=cv2.contourArea))
            (u, v), _, angle = rect
            x, y = pixel_to_world(H, u, v, TOP_HEIGHT)
            # image y points down, world y points up -> flip; a cube repeats every 90 deg
            cubes.append({"color": color, "x": x, "y": y, "angle": (-angle) % 90,
                          "box": cv2.boxPoints(rect)})
    return cubes


def draw_cubes(image, cubes, coords=True):
    """Draw box and color name (plus x, y in cm if coords) for each cube.
    Labels avoid each other and the other cubes' boxes."""
    out = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    boxes = [c["box"].astype(int) for c in cubes]
    rects = [(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()) for b in boxes]
    labels = []  # label rectangles already drawn

    def hits(x0, y0, w, h, others):
        return any(x0 < r[2] and x0 + w > r[0] and y0 - h < r[3] and y0 > r[1] for r in others)

    for i, (c, box) in enumerate(zip(cubes, boxes)):
        cv2.polylines(out, [box], True, (255, 255, 255), 2)
        text = c["color"] + (f" {100 * c['x']:.1f},{100 * c['y']:.1f}" if coords else "")
        (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
        x0 = int(np.clip(box[:, 0].mean() - tw / 2, 2, scene.W - tw - 2))
        y0 = int(box[:, 1].min()) - 8  # start just above the box
        others = rects[:i] + rects[i + 1:]
        while y0 > th and hits(x0, y0, tw, th, others + labels):
            y0 -= th + 4  # move up until it hits no other label or box
        labels.append((x0, y0 - th, x0 + tw, y0))
        cv2.putText(out, text, (x0, y0), font, 0.45, (0, 0, 0), 3)
        cv2.putText(out, text, (x0, y0), font, 0.45, (255, 255, 255), 1)
    return out


def project(pos):
    """Project a 3D world point to a pixel using the sim camera matrices."""
    vm = np.array(scene.view).reshape(4, 4).T
    pm = np.array(scene.proj).reshape(4, 4).T
    clip = pm @ vm @ np.array([*pos, 1.0])
    ndc = clip[:3] / clip[3]
    return (ndc[0] + 1) / 2 * scene.W, (1 - ndc[1]) / 2 * scene.H


if __name__ == "__main__":
    import pybullet as p

    for _ in range(120):  # let the cubes settle
        p.stepSimulation()
    image = scene.get_image()
    H = calibrate(image)

    # 1) height correction test, using ground-truth cube centres
    print("cube centre error (mm): before -> after height correction")
    for name, cid in scene.cubes:
        pos = p.getBasePositionAndOrientation(cid)[0]
        u, v = project(pos)
        h = pos[2] - scene.TABLE_TOP
        x0, y0 = pixel_to_world(H, u, v)
        x1, y1 = pixel_to_world(H, u, v, h)
        e0 = 1000 * np.hypot(x0 - pos[0], y0 - pos[1])
        e1 = 1000 * np.hypot(x1 - pos[0], y1 - pos[1])
        print(f"  {name:7s} {e0:6.2f} -> {e1:6.2f}")

    # 2) find cubes from the image and compare with the simulator
    found = find_cubes(image, H)
    truth = {}
    for name, cid in scene.cubes:
        pos, orn = p.getBasePositionAndOrientation(cid)
        yaw = np.degrees(p.getEulerFromQuaternion(orn)[2])
        truth[name] = (pos[0], pos[1], yaw % 90)

    print("find_cubes error vs PyBullet")
    for c in found:
        tx, ty, tyaw = truth[c["color"]]
        pos_err = 1000 * np.hypot(c["x"] - tx, c["y"] - ty)
        d = abs(c["angle"] - tyaw)
        ang_err = min(d, 90 - d)  # wrap-around at 90 deg
        print(f"  {c['color']:7s} x={c['x']:.3f} y={c['y']:.3f} angle={c['angle']:5.1f}"
              f"  pos err {pos_err:5.2f} mm  angle err {ang_err:4.1f} deg")
    print(f"found {len(found)} of {len(truth)} cubes")

    cv2.imshow("cubes", draw_cubes(image, found))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

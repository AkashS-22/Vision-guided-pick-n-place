import time

import numpy as np
import pybullet as p

import scene

ARM = list(range(7))  # arm joint indices
FINGERS = [9, 10]  # finger joint indices
EE = 11  # grasp target link (between the fingertips)
HOME = [0, -0.6, 0, -2.4, 0, 1.8, 0.785]  # tucked pose, out of the camera's way
OPEN, CLOSED = 0.04, 0.0  # finger joint targets (each finger)

TOP = scene.TABLE_TOP
HOVER = TOP + 0.20  # safe height above the table
GRASP = TOP + scene.CUBE  # fingertips at the cube's middle
BIN_FLOOR = TOP + 0.006  # top of the tray floor
DROP_GAP = 0.02  # release this far above the stack (m)

REALTIME = p.getConnectionInfo()["connectionMethod"] == p.GUI  # slow down only in the GUI

SPEED = 1.0  # global speed factor (below 1 = slower, e.g. for videos)
on_status = lambda text: None  # called with the current step name; replace to follow along

_finger_target = OPEN
_attached = None  # constraint id when the fallback is in use


def reset():
    """Put the arm back in the home pose with open fingers (also drops any constraint)."""
    global _finger_target, _attached
    if _attached is not None:
        p.removeConstraint(_attached)
        _attached = None
    _finger_target = OPEN
    for j, q in zip(ARM, HOME):
        p.resetJointState(scene.panda, j, q)
    # motors keep their old targets, so point them at home too
    p.setJointMotorControlArray(scene.panda, ARM, p.POSITION_CONTROL, HOME, forces=[200] * 7)
    for j in FINGERS:
        p.resetJointState(scene.panda, j, OPEN)
        p.changeDynamics(scene.panda, j, lateralFriction=1.5)  # grippy fingers


reset()


def step(n=1):
    """Step the simulation, holding the fingers at their target."""
    for _ in range(n):
        p.setJointMotorControlArray(scene.panda, FINGERS, p.POSITION_CONTROL,
                                    [_finger_target] * 2, forces=[40, 40])
        p.stepSimulation()
        if REALTIME:
            time.sleep(1 / 240)


def ee_pose():
    s = p.getLinkState(scene.panda, EE)
    return np.array(s[4]), s[5]


def gripper_down(yaw):
    """Orientation pointing straight down, rotated by yaw about the vertical."""
    return p.getQuaternionFromEuler([np.pi, 0, yaw])


def move_to(target, orn, speed=0.25):
    """Move the gripper in a straight line to target (m) at speed (m/s)."""
    start, _ = ee_pose()
    target = np.array(target)
    n = max(int(np.linalg.norm(target - start) / (speed * SPEED) * 240), int(60 / SPEED))
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)  # ease in / ease out
        q = p.calculateInverseKinematics(scene.panda, EE, start + s * (target - start), orn,
                                         restPoses=HOME + [OPEN] * 2, maxNumIterations=50)
        p.setJointMotorControlArray(scene.panda, ARM, p.POSITION_CONTROL, q[:7],
                                    forces=[200] * 7)
        step()
    step(60)  # settle


def move_joints(goal, duration=1.5):
    """Move smoothly in joint space (used for returning home)."""
    start = np.array([p.getJointState(scene.panda, j)[0] for j in ARM])
    n = int(duration / SPEED * 240)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)
        p.setJointMotorControlArray(scene.panda, ARM, p.POSITION_CONTROL,
                                    start + s * (np.array(goal) - start), forces=[200] * 7)
        step()
    step(60)


def set_gripper(target, steps=120):
    global _finger_target
    _finger_target = target
    step(steps)


def nearest_cube(x, y):
    """Body id of the cube closest to (x, y); only used to check the grasp."""
    return min((cid for _, cid in scene.cubes),
               key=lambda c: np.hypot(*(np.array(p.getBasePositionAndOrientation(c)[0][:2]) - [x, y])))


def holding(cid):
    """True if the cube is up off the table and in both fingers' hands."""
    z = p.getBasePositionAndOrientation(cid)[0][2]
    touch = all(p.getContactPoints(scene.panda, cid, linkIndexA=f) for f in FINGERS)
    return z > TOP + 0.05 and touch


def pick_and_place(x, y, angle):
    """Pick the cube at table (x, y) with rotation angle (deg) and drop it in the bin.
    Returns "grasp" (fingers held it), "constraint" (fallback used) or "failed"."""
    global _attached
    # cube faces repeat every 90 deg: choose the yaw closest to 0 to keep the wrist relaxed
    yaw = np.radians(angle)
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    orn = gripper_down(yaw)
    cid = nearest_cube(x, y)

    on_status("picking")
    set_gripper(OPEN, 30)
    move_to([x, y, HOVER], orn)  # above the cube, already rotated
    move_to([x, y, GRASP], orn, speed=0.1)  # go down slowly
    set_gripper(CLOSED)  # close the fingers
    move_to([x, y, HOVER], orn, speed=0.15)  # lift

    result = "grasp"
    if not holding(cid):
        # fallback: the cube may have squeezed out sideways, so go to where it is now
        # (from the simulator), go down and attach it to the hand with a constraint
        result = "constraint"
        set_gripper(OPEN, 60)
        pos, cube_orn = p.getBasePositionAndOrientation(cid)
        x, y = pos[0], pos[1]
        yaw = p.getEulerFromQuaternion(cube_orn)[2]
        orn = gripper_down((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        move_to([x, y, HOVER], orn)
        move_to([x, y, GRASP], orn, speed=0.1)
        set_gripper(CLOSED, 60)
        hand_pos, hand_orn = ee_pose()
        cube_pos, cube_orn = p.getBasePositionAndOrientation(cid)
        inv_pos, inv_orn = p.invertTransform(hand_pos, hand_orn)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, cube_pos, cube_orn)
        _attached = p.createConstraint(scene.panda, EE, cid, -1, p.JOINT_FIXED, [0, 0, 0],
                                       rel_pos, [0, 0, 0], rel_orn)
        move_to([x, y, HOVER], orn, speed=0.15)

    on_status("moving to bin")
    # cubes are stacked in the bin; release just above the current top of the stack
    lo, hi = p.getAABB(scene.bin_id)
    top = BIN_FLOOR
    for _, other in scene.cubes:
        if other != cid:
            c = p.getBasePositionAndOrientation(other)[0]
            if lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1]:
                top = max(top, c[2] + scene.CUBE)
    release_z = top + scene.CUBE + DROP_GAP  # hand height with the cube just above the stack
    bx, by = scene.BIN_POS
    down = gripper_down(0)
    safe_z = release_z + 0.12  # clear of the stack and the bin walls
    move_to([bx, by, safe_z], down)  # above the stack
    on_status("placing")
    move_to([bx, by, release_z], down, speed=0.1)  # lower the cube onto it
    if _attached is not None:
        p.removeConstraint(_attached)
        _attached = None
    set_gripper(OPEN)  # release
    on_status("returning")
    step(60)  # let it settle
    move_to([bx, by, safe_z], down, speed=0.15)  # straight up, so the arm never drags the stack
    move_joints(HOME)  # back home

    # check the cube really ended up in the bin
    lo, hi = p.getAABB(scene.bin_id)
    pos = p.getBasePositionAndOrientation(cid)[0]
    if not (lo[0] < pos[0] < hi[0] and lo[1] < pos[1] < hi[1]):
        return "failed"
    return result


if __name__ == "__main__":
    # test on one cube using its true pose from the simulator
    step(120)
    name, cid = scene.cubes[0]
    pos, orn = p.getBasePositionAndOrientation(cid)
    angle = np.degrees(p.getEulerFromQuaternion(orn)[2])
    print(name, "->", pick_and_place(pos[0], pos[1], angle))

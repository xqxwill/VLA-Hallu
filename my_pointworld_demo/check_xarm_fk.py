import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import numpy as np


ROOT = Path(__file__).resolve().parent
URDF_PATH = ROOT / "robot" / "xarm6_with_gripper.urdf"
STATE_PATH = ROOT / "robot_state.json"


def rpy_to_matrix(rpy):
    roll, pitch, yaw = rpy

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([
        [1, 0, 0],
        [0, cr, -sr],
        [0, sr, cr],
    ], dtype=np.float64)

    ry = np.array([
        [cp, 0, sp],
        [0, 1, 0],
        [-sp, 0, cp],
    ], dtype=np.float64)

    rz = np.array([
        [cy, -sy, 0],
        [sy, cy, 0],
        [0, 0, 1],
    ], dtype=np.float64)

    return rz @ ry @ rx


def axis_angle_to_matrix(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)

    axis = axis / norm
    x, y, z = axis

    c = math.cos(angle)
    s = math.sin(angle)
    C = 1 - c

    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def make_transform(xyz=None, rpy=None):
    T = np.eye(4, dtype=np.float64)

    if xyz is not None:
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)

    if rpy is not None:
        T[:3, :3] = rpy_to_matrix(rpy)

    return T


def parse_float_list(text, default):
    if text is None:
        return default
    return [float(x) for x in text.split()]


def parse_urdf(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    children = defaultdict(list)
    joints = {}

    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        jtype = joint.attrib["type"]

        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]

        origin = joint.find("origin")
        if origin is not None:
            xyz = parse_float_list(origin.attrib.get("xyz"), [0.0, 0.0, 0.0])
            rpy = parse_float_list(origin.attrib.get("rpy"), [0.0, 0.0, 0.0])
        else:
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]

        axis_tag = joint.find("axis")
        if axis_tag is not None:
            axis = parse_float_list(axis_tag.attrib.get("xyz"), [1.0, 0.0, 0.0])
        else:
            axis = [1.0, 0.0, 0.0]

        info = {
            "name": name,
            "type": jtype,
            "parent": parent,
            "child": child,
            "origin_xyz": xyz,
            "origin_rpy": rpy,
            "axis": axis,
        }

        children[parent].append(info)
        joints[name] = info

    return children, joints


def joint_motion_transform(jtype, axis, q):
    T = np.eye(4, dtype=np.float64)

    if jtype in ["revolute", "continuous"]:
        T[:3, :3] = axis_angle_to_matrix(axis, q)
    elif jtype == "prismatic":
        T[:3, 3] = np.asarray(axis, dtype=np.float64) * q
    elif jtype == "fixed":
        pass
    else:
        pass

    return T


def compute_link_transforms(children, joint_values, root_link="world"):
    transforms = {root_link: np.eye(4, dtype=np.float64)}
    stack = [root_link]

    while stack:
        parent = stack.pop()
        T_parent = transforms[parent]

        for joint in children.get(parent, []):
            name = joint["name"]
            child = joint["child"]
            jtype = joint["type"]

            T_origin = make_transform(joint["origin_xyz"], joint["origin_rpy"])
            q = joint_values.get(name, 0.0)
            T_motion = joint_motion_transform(jtype, joint["axis"], q)

            # URDF convention: parent -> child = origin transform followed by joint motion
            T_child = T_parent @ T_origin @ T_motion

            transforms[child] = T_child
            stack.append(child)

    return transforms


def main():
    with open(STATE_PATH, "r") as f:
        state = json.load(f)

    joint_names = state["joint_names"]
    joint_positions = state["joint_positions"]
    unit = state.get("unit", "rad")

    if unit == "degree":
        joint_positions_rad = [math.radians(x) for x in joint_positions]
    elif unit == "rad":
        joint_positions_rad = joint_positions
    else:
        raise ValueError(f"Unknown unit: {unit}")

    joint_values = dict(zip(joint_names, joint_positions_rad))

    print("=" * 80)
    print("Loaded robot state")
    print("joint_names:", joint_names)
    print("joint_positions:", joint_positions)
    print("unit:", unit)
    print("joint_positions_rad:", joint_positions_rad)

    children, joints = parse_urdf(URDF_PATH)

    print("=" * 80)
    print("Checking target joint names")
    for name in joint_names:
        if name in joints:
            print(f"[OK] {name}")
        else:
            print(f"[MISSING] {name}")

    transforms = compute_link_transforms(children, joint_values, root_link="world")

    print("=" * 80)
    print("Important link positions from FK")
    for link in ["link_base", "link6", "link_eef", "xarm_gripper_base_link", "link_tcp"]:
        if link not in transforms:
            print(f"[MISSING LINK] {link}")
            continue

        p_m = transforms[link][:3, 3]
        p_mm = p_m * 1000.0
        print(f"{link:25s} position_m  = {p_m}")
        print(f"{link:25s} position_mm = {p_mm}")

    if "tcp_pose" in state and "link_tcp" in transforms:
        expected_mm = np.asarray(state["tcp_pose"]["position_mm"], dtype=np.float64)
        fk_mm = transforms["link_tcp"][:3, 3] * 1000.0
        err = fk_mm - expected_mm

        print("=" * 80)
        print("Compare FK link_tcp with xArm displayed TCP")
        print("xArm displayed TCP mm:", expected_mm)
        print("URDF FK link_tcp mm:  ", fk_mm)
        print("difference mm:        ", err)
        print("L2 error mm:          ", np.linalg.norm(err))

        print("=" * 80)
        if np.linalg.norm(err) < 10:
            print("[GOOD] FK TCP is close to xArm displayed TCP.")
        elif np.linalg.norm(err) < 50:
            print("[WARN] FK TCP is somewhat different. Still may be usable for rough demo.")
        else:
            print("[BAD] FK TCP differs a lot. Need to check unit, TCP definition, or URDF base frame.")

    print("=" * 80)
    print("Done.")


if __name__ == "__main__":
    main()
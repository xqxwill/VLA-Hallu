import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parent
URDF_PATH = ROOT / "robot" / "xarm6_with_gripper.urdf"
STATE_PATH = ROOT / "robot_state.json"
ROBOT_DIR = ROOT / "robot"

OUT_PLY = ROOT / "xarm_current_pointcloud.ply"

POINTS_PER_MESH = 3000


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


def resolve_mesh_path(filename):
    if filename.startswith("package://xarm_description/"):
        rel = filename.replace("package://xarm_description/", "xarm_description/")
        return ROBOT_DIR / rel

    if filename.startswith("file://"):
        return Path(filename.replace("file://", ""))

    return (URDF_PATH.parent / filename).resolve()


def parse_urdf(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    children = defaultdict(list)
    joints = {}
    link_visuals = defaultdict(list)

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

    for link in root.findall("link"):
        link_name = link.attrib["name"]

        for visual in link.findall("visual"):
            origin = visual.find("origin")
            if origin is not None:
                xyz = parse_float_list(origin.attrib.get("xyz"), [0.0, 0.0, 0.0])
                rpy = parse_float_list(origin.attrib.get("rpy"), [0.0, 0.0, 0.0])
            else:
                xyz = [0.0, 0.0, 0.0]
                rpy = [0.0, 0.0, 0.0]

            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue

            filename = mesh.attrib.get("filename")
            scale = parse_float_list(mesh.attrib.get("scale"), [1.0, 1.0, 1.0])

            link_visuals[link_name].append({
                "filename": filename,
                "scale": scale,
                "origin_xyz": xyz,
                "origin_rpy": rpy,
            })

    return children, joints, link_visuals


def joint_motion_transform(jtype, axis, q):
    T = np.eye(4, dtype=np.float64)

    if jtype in ["revolute", "continuous"]:
        T[:3, :3] = axis_angle_to_matrix(axis, q)
    elif jtype == "prismatic":
        T[:3, 3] = np.asarray(axis, dtype=np.float64) * q
    elif jtype == "fixed":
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

            T_child = T_parent @ T_origin @ T_motion

            transforms[child] = T_child
            stack.append(child)

    return transforms


def transform_points(points, T):
    ones = np.ones((len(points), 1), dtype=np.float64)
    pts_h = np.concatenate([points, ones], axis=1)
    out = (T @ pts_h.T).T[:, :3]
    return out


def write_ply(path, points, colors=None):
    points = points.astype(np.float32)

    if colors is None:
        colors = np.tile(np.array([[180, 180, 180]], dtype=np.uint8), (len(points), 1))
    else:
        colors = colors.astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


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

    children, joints, link_visuals = parse_urdf(URDF_PATH)
    link_T = compute_link_transforms(children, joint_values, root_link="world")

    all_points = []
    all_colors = []

    print("=" * 80)
    print("Sampling xArm visual meshes")
    print("URDF:", URDF_PATH)
    print("Output:", OUT_PLY)

    for link_name, visuals in link_visuals.items():
        if link_name not in link_T:
            print(f"[SKIP] link transform not found: {link_name}")
            continue

        for visual in visuals:
            mesh_path = resolve_mesh_path(visual["filename"])

            if not mesh_path.exists():
                print(f"[MISSING] {visual['filename']}")
                continue

            mesh = trimesh.load(mesh_path, force="mesh")

            if mesh.is_empty:
                print(f"[EMPTY] {mesh_path}")
                continue

            scale = np.asarray(visual["scale"], dtype=np.float64)
            mesh.apply_scale(scale)

            n_sample = min(POINTS_PER_MESH, max(500, len(mesh.vertices)))
            pts, _ = trimesh.sample.sample_surface(mesh, n_sample)

            T_visual = make_transform(visual["origin_xyz"], visual["origin_rpy"])
            T_world = link_T[link_name] @ T_visual

            pts_world = transform_points(pts, T_world)

            all_points.append(pts_world)

            color = np.array([[180, 180, 180]], dtype=np.uint8)
            all_colors.append(np.tile(color, (len(pts_world), 1)))

            print(f"[OK] {link_name:25s} {mesh_path.name:25s} points={len(pts_world)}")

    if not all_points:
        raise RuntimeError("No mesh points sampled.")

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    write_ply(OUT_PLY, points, colors)

    print("=" * 80)
    print(f"Saved robot point cloud: {OUT_PLY}")
    print("num points:", len(points))
    print("min xyz m:", points.min(axis=0))
    print("max xyz m:", points.max(axis=0))
    print("mean xyz m:", points.mean(axis=0))

    if "tcp_pose" in state:
        tcp_expected = np.asarray(state["tcp_pose"]["position_mm"], dtype=np.float64) / 1000.0
        print("xArm displayed TCP m:", tcp_expected)

    if "link_tcp" in link_T:
        print("URDF FK link_tcp m:", link_T["link_tcp"][:3, 3])


if __name__ == "__main__":
    main()
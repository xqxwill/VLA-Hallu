import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

EXTR_PATH = ROOT / "rough_extrinsics.json"

CAM0_PLY = ROOT / "cam0_pointcloud.ply"
CAM1_PLY = ROOT / "cam1_pointcloud.ply"
ROBOT_PLY = ROOT / "xarm_current_pointcloud.ply"

OUT_CAM0_BASE = ROOT / "cam0_pointcloud_in_base.ply"
OUT_CAM1_BASE = ROOT / "cam1_pointcloud_in_base.ply"
OUT_MERGED = ROOT / "merged_scene_robot_rough.ply"


def read_ascii_ply_xyzrgb(path):
    path = Path(path)
    with open(path, "r") as f:
        first = f.readline().strip()
        if first != "ply":
            raise ValueError(f"{path} is not a PLY file")

        n = None
        while True:
            line = f.readline().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break

        data = np.loadtxt(f, max_rows=n)

    xyz = data[:, :3].astype(np.float64)

    if data.shape[1] >= 6:
        rgb = data[:, 3:6].astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)

    return xyz, rgb


def write_ascii_ply_xyzrgb(path, xyz, rgb):
    path = Path(path)
    xyz = xyz.astype(np.float32)
    rgb = rgb.astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


def transform_points(xyz, T):
    ones = np.ones((len(xyz), 1), dtype=np.float64)
    xyz_h = np.concatenate([xyz, ones], axis=1)
    out = (T @ xyz_h.T).T[:, :3]
    return out


def print_stats(name, xyz):
    print("=" * 80)
    print(name)
    print("num points:", len(xyz))
    print("min xyz:", xyz.min(axis=0))
    print("max xyz:", xyz.max(axis=0))
    print("mean xyz:", xyz.mean(axis=0))
    print("z p01/p50/p99:", np.percentile(xyz[:, 2], [1, 50, 99]))


def main():
    with open(EXTR_PATH, "r") as f:
        extr = json.load(f)

    T_base_cam0 = np.asarray(extr["cam0"]["T_base_cam"], dtype=np.float64)
    T_base_cam1 = np.asarray(extr["cam1"]["T_base_cam"], dtype=np.float64)

    cam0_xyz, cam0_rgb = read_ascii_ply_xyzrgb(CAM0_PLY)
    cam1_xyz, cam1_rgb = read_ascii_ply_xyzrgb(CAM1_PLY)
    robot_xyz, robot_rgb = read_ascii_ply_xyzrgb(ROBOT_PLY)

    cam0_base = transform_points(cam0_xyz, T_base_cam0)
    cam1_base = transform_points(cam1_xyz, T_base_cam1)

    # 为了在合并点云里更容易看见机器人，把机器人点云染成红色
    robot_vis_rgb = np.zeros_like(robot_rgb)
    robot_vis_rgb[:, 0] = 255
    robot_vis_rgb[:, 1] = 40
    robot_vis_rgb[:, 2] = 40

    write_ascii_ply_xyzrgb(OUT_CAM0_BASE, cam0_base, cam0_rgb)
    write_ascii_ply_xyzrgb(OUT_CAM1_BASE, cam1_base, cam1_rgb)

    merged_xyz = np.concatenate([cam0_base, cam1_base, robot_xyz], axis=0)
    merged_rgb = np.concatenate([cam0_rgb, cam1_rgb, robot_vis_rgb], axis=0)

    write_ascii_ply_xyzrgb(OUT_MERGED, merged_xyz, merged_rgb)

    print_stats("cam0 in base", cam0_base)
    print_stats("cam1 in base", cam1_base)
    print_stats("robot in base", robot_xyz)
    print_stats("merged", merged_xyz)

    print("=" * 80)
    print("Saved:")
    print(OUT_CAM0_BASE)
    print(OUT_CAM1_BASE)
    print(OUT_MERGED)
    print("=" * 80)
    print("说明：")
    print("1. 红色点云是 xArm 当前机器人模型。")
    print("2. 其他彩色点云来自两个 RGB-D 相机。")
    print("3. 如果红色机械臂和场景里的真实机械臂错开很多，说明粗外参需要调整。")


if __name__ == "__main__":
    main()
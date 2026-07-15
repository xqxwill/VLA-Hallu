import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

CAMERA_JSON = DATA / "camera.json"
if not CAMERA_JSON.exists():
    CAMERA_JSON = DATA / "cameras.json"

ACTION_JSON = DATA / "action.json"

POINTCLOUD_PLY = OUT / "fused_base_pointcloud_cropped.ply"

NPZ_PATH = OUT / "custom_mujoco_demo.npz"
CHECK_PLY = OUT / "custom_mujoco_scene_12000_check.ply"

MAX_SCENE_POINTS = 12000
RNG = np.random.default_rng(42)


def read_ascii_ply(path):
    with open(path, "r") as f:
        lines = f.readlines()

    n_vertices = None
    end_idx = None

    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            n_vertices = int(line.strip().split()[-1])
        if line.strip() == "end_header":
            end_idx = i
            break

    if n_vertices is None or end_idx is None:
        raise ValueError(f"Invalid PLY: {path}")

    arr = np.loadtxt(lines[end_idx + 1:end_idx + 1 + n_vertices], dtype=np.float64)

    points = arr[:, :3].astype(np.float32)
    colors = arr[:, 3:6].astype(np.uint8)

    return points, colors


def write_ply(path, points, colors):
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def summarize(name, x):
    print(f"\n[{name}]")
    print("  shape:", x.shape)
    print("  dtype:", x.dtype)
    if x.ndim == 2 and x.shape[1] == 3:
        print("  min xyz:", x.min(axis=0).tolist())
        print("  max xyz:", x.max(axis=0).tolist())
        print("  mean xyz:", x.mean(axis=0).tolist())
        print("  p01/p50/p99 z:", np.percentile(x[:, 2], [1, 50, 99]).tolist())


def main():
    if not POINTCLOUD_PLY.exists():
        raise FileNotFoundError(POINTCLOUD_PLY)
    if not CAMERA_JSON.exists():
        raise FileNotFoundError(CAMERA_JSON)
    if not ACTION_JSON.exists():
        raise FileNotFoundError(ACTION_JSON)

    print("ROOT:", ROOT)
    print("pointcloud:", POINTCLOUD_PLY)
    print("camera_json:", CAMERA_JSON)
    print("action_json:", ACTION_JSON)

    points, colors = read_ascii_ply(POINTCLOUD_PLY)
    print("\nOriginal fused cropped points:", points.shape[0])

    if points.shape[0] >= MAX_SCENE_POINTS:
        idx = RNG.choice(points.shape[0], MAX_SCENE_POINTS, replace=False)
        scene_points = points[idx]
        scene_colors = colors[idx]
    else:
        # 点数不足时允许有放回采样，保持固定 12000
        idx = RNG.choice(points.shape[0], MAX_SCENE_POINTS, replace=True)
        scene_points = points[idx]
        scene_colors = colors[idx]

    scene_colors_float = scene_colors.astype(np.float32) / 255.0

    with open(CAMERA_JSON, "r") as f:
        camera_data = json.load(f)

    with open(ACTION_JSON, "r") as f:
        action_data = json.load(f)

    joint_positions = np.array(action_data["joint_positions"], dtype=np.float32)
    gripper_positions = np.array(action_data.get("gripper_positions", []), dtype=np.float32)

    if joint_positions.shape != (11, 7):
        raise ValueError(f"joint_positions should be (11, 7), got {joint_positions.shape}")

    if gripper_positions.size == 0:
        gripper_positions = np.full((11,), 0.04, dtype=np.float32)

    if gripper_positions.shape != (11,):
        raise ValueError(f"gripper_positions should be (11,), got {gripper_positions.shape}")

    # 相机矩阵保存成 numpy，方便后面脚本直接读取
    cam_names = []
    K_list = []
    T_base_cam_list = []
    T_cam_base_list = []

    for cam_name in ["cam_left", "cam_right"]:
        cam = camera_data["cameras"][cam_name]
        K = np.array(cam["intrinsic"]["K"], dtype=np.float32)
        T_base_cam = np.array(cam["extrinsic"]["T_base_cam"], dtype=np.float32)
        T_cam_base = np.array(cam["extrinsic"]["T_cam_base"], dtype=np.float32)

        cam_names.append(cam_name)
        K_list.append(K)
        T_base_cam_list.append(T_base_cam)
        T_cam_base_list.append(T_cam_base)

    K_array = np.stack(K_list, axis=0)
    T_base_cam_array = np.stack(T_base_cam_list, axis=0)
    T_cam_base_array = np.stack(T_cam_base_list, axis=0)

    np.savez_compressed(
        NPZ_PATH,
        scene_points=scene_points.astype(np.float32),
        scene_colors=scene_colors_float.astype(np.float32),
        scene_colors_uint8=scene_colors.astype(np.uint8),
        joint_positions=joint_positions.astype(np.float32),
        gripper_positions=gripper_positions.astype(np.float32),
        K=K_array,
        T_base_cam=T_base_cam_array,
        T_cam_base=T_cam_base_array,
        cam_names=np.array(cam_names),
        max_scene_points=np.array(MAX_SCENE_POINTS, dtype=np.int32),
        source_pointcloud=str(POINTCLOUD_PLY),
        coordinate_frame="franka_base/link0",
    )

    write_ply(CHECK_PLY, scene_points, scene_colors)

    summarize("scene_points", scene_points)
    summarize("scene_colors_float", scene_colors_float)
    print("\n[joint_positions]")
    print("  shape:", joint_positions.shape)
    print("  first q:", joint_positions[0].tolist())
    print("  last q:", joint_positions[-1].tolist())
    print("  delta last-first:", (joint_positions[-1] - joint_positions[0]).tolist())

    print("\n[cameras]")
    print("  cam_names:", cam_names)
    print("  K shape:", K_array.shape)
    print("  T_base_cam shape:", T_base_cam_array.shape)
    print("  T_cam_base shape:", T_cam_base_array.shape)

    print("\nSaved:")
    print(" ", NPZ_PATH)
    print(" ", CHECK_PLY)

    print("\n[DONE] custom mujoco npz created.")


if __name__ == "__main__":
    main()

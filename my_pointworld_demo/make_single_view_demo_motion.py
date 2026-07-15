import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

SELECT_CAM = "cam0"          # 如果 cam1 更好，改成 "cam1"
PUSH_DIR_BASE = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # 默认沿 xArm base +X 推
PUSH_DISTANCE_M = 0.05       # 推 5 cm
NUM_STEPS = 11               # 当前帧 + 未来 10 步

MAX_SCENE_POINTS = 12000     # 对齐 PointWorld small-droid 的 max_scene_points
MAX_ROBOT_POINTS = 500       # 对齐 PointWorld small-droid 的 max_robot_points

EXTR_PATH = ROOT / "rough_extrinsics.json"
STATE_PATH = ROOT / "robot_state.json"

ROBOT_PLY = ROOT / "xarm_current_pointcloud.ply"

OUT_NPZ = ROOT / "custom_single_view_demo.npz"
OUT_CHECK_PLY = ROOT / "custom_single_view_demo_check.ply"


def read_ascii_ply_xyzrgb(path):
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
    return (T @ xyz_h.T).T[:, :3]


def sample_points(xyz, rgb, n):
    if len(xyz) <= n:
        return xyz, rgb

    idx = np.random.choice(len(xyz), n, replace=False)
    return xyz[idx], rgb[idx]


def main():
    np.random.seed(0)

    with open(EXTR_PATH, "r") as f:
        extr = json.load(f)

    with open(STATE_PATH, "r") as f:
        state = json.load(f)

    tcp_m = np.asarray(state["tcp_pose"]["position_mm"], dtype=np.float64) / 1000.0

    T_base_cam = np.asarray(extr[SELECT_CAM]["T_base_cam"], dtype=np.float64)

    cam_ply = ROOT / f"{SELECT_CAM}_pointcloud.ply"

    scene_cam_xyz, scene_rgb = read_ascii_ply_xyzrgb(cam_ply)
    robot_xyz, robot_rgb = read_ascii_ply_xyzrgb(ROBOT_PLY)

    scene_base_xyz = transform_points(scene_cam_xyz, T_base_cam)

    # 下采样场景点，匹配 PointWorld 小模型的输入规模
    scene_base_xyz, scene_rgb = sample_points(scene_base_xyz, scene_rgb, MAX_SCENE_POINTS)

    # 选取靠近 TCP 的机器人点，作为“虚拟夹爪/末端执行器”点云
    dist_to_tcp = np.linalg.norm(robot_xyz - tcp_m[None, :], axis=1)

    # 半径可以根据情况调。0.22m 通常能覆盖 xArm 夹爪和末端附近区域。
    gripper_mask = dist_to_tcp < 0.22
    gripper_xyz = robot_xyz[gripper_mask]

    if len(gripper_xyz) < 100:
        print("[WARN] Too few gripper points selected. Using nearest robot points to TCP.")
        idx = np.argsort(dist_to_tcp)[:MAX_ROBOT_POINTS]
        gripper_xyz = robot_xyz[idx]

    # 采样机器人点到 500 个
    dummy_rgb = np.full((len(gripper_xyz), 3), 255, dtype=np.uint8)
    gripper_xyz, _ = sample_points(gripper_xyz, dummy_rgb, MAX_ROBOT_POINTS)

    if len(gripper_xyz) < MAX_ROBOT_POINTS:
        repeat_idx = np.random.choice(len(gripper_xyz), MAX_ROBOT_POINTS - len(gripper_xyz), replace=True)
        gripper_xyz = np.concatenate([gripper_xyz, gripper_xyz[repeat_idx]], axis=0)

    push_dir = PUSH_DIR_BASE / (np.linalg.norm(PUSH_DIR_BASE) + 1e-12)
    displacement = push_dir * PUSH_DISTANCE_M

    robot_points_traj = []
    tcp_traj = []

    for t in range(NUM_STEPS):
        alpha = t / (NUM_STEPS - 1)
        offset = alpha * displacement

        robot_points_traj.append(gripper_xyz + offset[None, :])
        tcp_traj.append(tcp_m + offset)

    robot_points_traj = np.stack(robot_points_traj, axis=0).astype(np.float32)
    tcp_traj = np.stack(tcp_traj, axis=0).astype(np.float32)

    np.savez(
        OUT_NPZ,
        selected_cam=SELECT_CAM,
        scene_points=scene_base_xyz.astype(np.float32),
        scene_colors=scene_rgb.astype(np.uint8),
        robot_points_traj=robot_points_traj,
        tcp_traj=tcp_traj,
        T_base_cam=T_base_cam.astype(np.float32),
        push_dir_base=push_dir.astype(np.float32),
        push_distance_m=np.float32(PUSH_DISTANCE_M),
    )

    # 生成检查 PLY：
    # 场景点云：原 RGB 颜色
    # 当前夹爪点：红色
    # 最终夹爪点：蓝色
    robot_t0 = robot_points_traj[0]
    robot_t10 = robot_points_traj[-1]

    red = np.zeros((len(robot_t0), 3), dtype=np.uint8)
    red[:, 0] = 255
    red[:, 1] = 40
    red[:, 2] = 40

    blue = np.zeros((len(robot_t10), 3), dtype=np.uint8)
    blue[:, 0] = 40
    blue[:, 1] = 80
    blue[:, 2] = 255

    check_xyz = np.concatenate([scene_base_xyz, robot_t0, robot_t10], axis=0)
    check_rgb = np.concatenate([scene_rgb, red, blue], axis=0)

    write_ascii_ply_xyzrgb(OUT_CHECK_PLY, check_xyz, check_rgb)

    print("=" * 80)
    print("Custom single-view demo package generated.")
    print("selected camera:", SELECT_CAM)
    print("scene points:", scene_base_xyz.shape)
    print("robot_points_traj:", robot_points_traj.shape)
    print("tcp_traj:", tcp_traj.shape)
    print("tcp start m:", tcp_traj[0])
    print("tcp end m:", tcp_traj[-1])
    print("push_dir_base:", push_dir)
    print("push_distance_m:", PUSH_DISTANCE_M)
    print("=" * 80)
    print("Saved:")
    print(OUT_NPZ)
    print(OUT_CHECK_PLY)
    print("=" * 80)
    print("Check PLY colors:")
    print("scene: RGB colors")
    print("red: current gripper / TCP area")
    print("blue: future gripper / TCP area after push")


if __name__ == "__main__":
    main()
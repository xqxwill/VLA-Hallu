from pathlib import Path
import time

import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

NPZ_PATH = OUT / "custom_mujoco_demo_with_robot.npz"
PORT = 8080


def make_axis_points(length=0.45, n=80):
    xs = np.linspace(0, length, n)
    zeros = np.zeros_like(xs)

    x_axis = np.stack([xs, zeros, zeros], axis=1)
    y_axis = np.stack([zeros, xs, zeros], axis=1)
    z_axis = np.stack([zeros, zeros, xs], axis=1)

    points = np.concatenate([x_axis, y_axis, z_axis], axis=0).astype(np.float32)

    colors = np.concatenate([
        np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (n, 1)),
        np.tile(np.array([[0, 255, 0]], dtype=np.uint8), (n, 1)),
        np.tile(np.array([[0, 0, 255]], dtype=np.uint8), (n, 1)),
    ], axis=0)

    return points, colors


def make_traj_points(robot_points_traj):
    """
    把 500 个机器人点的运动轨迹全部铺开。
    每个点 11 帧，共 5500 个轨迹点。
    """
    T, N, _ = robot_points_traj.shape
    points = robot_points_traj.reshape(T * N, 3).astype(np.float32)

    # 从浅到深的简单颜色，frame 越靠后越蓝
    colors = np.zeros((T * N, 3), dtype=np.uint8)
    for t in range(T):
        start = t * N
        end = (t + 1) * N
        alpha = t / max(T - 1, 1)
        colors[start:end, 0] = int(255 * (1.0 - alpha))
        colors[start:end, 1] = int(80)
        colors[start:end, 2] = int(255 * alpha)

    return points, colors


def make_frame_color(t, T, N):
    alpha = t / max(T - 1, 1)
    color = np.array([
        int(255 * (1.0 - alpha)),
        30,
        int(255 * alpha),
    ], dtype=np.uint8)
    return np.tile(color[None, :], (N, 1))


def summarize(name, arr):
    print(f"\n[{name}]")
    print("  shape:", arr.shape)
    print("  dtype:", arr.dtype)
    if arr.ndim == 2 and arr.shape[1] == 3:
        print("  min xyz:", arr.min(axis=0).tolist())
        print("  max xyz:", arr.max(axis=0).tolist())
        print("  mean xyz:", arr.mean(axis=0).tolist())


def main():
    if not NPZ_PATH.exists():
        raise FileNotFoundError(NPZ_PATH)

    demo = np.load(NPZ_PATH, allow_pickle=True)

    scene_points = demo["scene_points"].astype(np.float32)
    scene_colors = demo["scene_colors"]

    if scene_colors.dtype != np.uint8:
        scene_colors = (scene_colors * 255.0).clip(0, 255).astype(np.uint8)

    robot_points_traj = demo["robot_points_traj"].astype(np.float32)

    T, N, _ = robot_points_traj.shape

    print("NPZ:", NPZ_PATH)
    summarize("scene_points", scene_points)
    summarize("robot_points_traj frame0", robot_points_traj[0])
    summarize("robot_points_traj frame10", robot_points_traj[-1])

    disp = np.linalg.norm(robot_points_traj[-1] - robot_points_traj[0], axis=1)
    print("\n[robot displacement]")
    print("  min/max/mean:", float(disp.min()), float(disp.max()), float(disp.mean()))
    print("  p01/p50/p99:", np.percentile(disp, [1, 50, 99]).tolist())

    server = viser.ViserServer(port=PORT)

    print()
    print(f"Viser server started: http://127.0.0.1:{PORT}")
    print("红轴 = base +X, 绿轴 = base +Y, 蓝轴 = base +Z")
    print("GUI 里拖动 frame slider，可以看机器人点云动作轨迹。")

    # base 坐标轴
    axis_pts, axis_cols = make_axis_points()
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 场景点云
    server.scene.add_point_cloud(
        name="/scene_points",
        points=scene_points,
        colors=scene_colors,
        point_size=0.004,
    )

    # 机器人整段轨迹点
    traj_pts, traj_cols = make_traj_points(robot_points_traj)
    server.scene.add_point_cloud(
        name="/robot_traj_all_frames",
        points=traj_pts,
        colors=traj_cols,
        point_size=0.006,
        visible=True,
    )

    # 当前帧机器人点云
    robot_colors = make_frame_color(0, T, N)
    server.scene.add_point_cloud(
        name="/robot_current_frame",
        points=robot_points_traj[0],
        colors=robot_colors,
        point_size=0.018,
        visible=True,
    )

    # frame0 / frame10 对照
    red = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (N, 1))
    blue = np.tile(np.array([[0, 80, 255]], dtype=np.uint8), (N, 1))

    server.scene.add_point_cloud(
        name="/robot_frame0_red",
        points=robot_points_traj[0],
        colors=red,
        point_size=0.012,
        visible=False,
    )

    server.scene.add_point_cloud(
        name="/robot_frame10_blue",
        points=robot_points_traj[-1],
        colors=blue,
        point_size=0.012,
        visible=False,
    )

    # GUI
    frame_slider = server.gui.add_slider(
        "frame",
        min=0,
        max=T - 1,
        step=1,
        initial_value=0,
    )

    show_traj = server.gui.add_checkbox(
        "show all robot trajectory points",
        initial_value=True,
    )

    show_frame0_10 = server.gui.add_checkbox(
        "show frame0 red / frame10 blue",
        initial_value=False,
    )

    scene_size = server.gui.add_slider(
        "scene point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.004,
    )

    robot_size = server.gui.add_slider(
        "robot point size",
        min=0.005,
        max=0.05,
        step=0.001,
        initial_value=0.018,
    )

    def update_current_robot():
        t = int(frame_slider.value)
        colors = make_frame_color(t, T, N)
        server.scene.add_point_cloud(
            name="/robot_current_frame",
            points=robot_points_traj[t],
            colors=colors,
            point_size=float(robot_size.value),
            visible=True,
        )

    @frame_slider.on_update
    def _(_event):
        update_current_robot()

    @robot_size.on_update
    def _(_event):
        update_current_robot()

    @scene_size.on_update
    def _(_event):
        server.scene.add_point_cloud(
            name="/scene_points",
            points=scene_points,
            colors=scene_colors,
            point_size=float(scene_size.value),
            visible=True,
        )

    @show_traj.on_update
    def _(_event):
        server.scene.set_visibility("/robot_traj_all_frames", show_traj.value)

    @show_frame0_10.on_update
    def _(_event):
        server.scene.set_visibility("/robot_frame0_red", show_frame0_10.value)
        server.scene.set_visibility("/robot_frame10_blue", show_frame0_10.value)

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

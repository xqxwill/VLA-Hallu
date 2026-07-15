from pathlib import Path
import time

import numpy as np
import viser


ROOT = Path(__file__).resolve().parent
NPZ_PATH = ROOT / "custom_single_view_demo.npz"

PORT = 8080


def main():
    data = np.load(NPZ_PATH)

    scene_points = data["scene_points"].astype(np.float32)
    scene_colors = data["scene_colors"].astype(np.uint8)
    robot_points_traj = data["robot_points_traj"].astype(np.float32)
    tcp_traj = data["tcp_traj"].astype(np.float32)

    num_frames = robot_points_traj.shape[0]

    print("=" * 80)
    print("Loaded:", NPZ_PATH)
    print("scene_points:", scene_points.shape)
    print("robot_points_traj:", robot_points_traj.shape)
    print("tcp_traj:", tcp_traj.shape)
    print("num_frames:", num_frames)
    print("=" * 80)

    server = viser.ViserServer(port=PORT)

    server.scene.add_frame(
        name="/xarm_base",
        axes_length=0.15,
        axes_radius=0.005,
    )

    server.scene.add_point_cloud(
        name="/scene_points",
        points=scene_points,
        colors=scene_colors,
        point_size=0.003,
    )

    # TCP 轨迹，用蓝色点显示 11 个未来位置
    tcp_colors = np.zeros((len(tcp_traj), 3), dtype=np.uint8)
    tcp_colors[:, 0] = 40
    tcp_colors[:, 1] = 120
    tcp_colors[:, 2] = 255

    server.scene.add_point_cloud(
        name="/tcp_traj_all",
        points=tcp_traj,
        colors=tcp_colors,
        point_size=0.018,
    )

    frame_slider = server.gui.add_slider(
        "Frame",
        min=0,
        max=num_frames - 1,
        step=1,
        initial_value=0,
    )

    point_size_slider = server.gui.add_slider(
        "Robot point size",
        min=0.002,
        max=0.02,
        step=0.001,
        initial_value=0.006,
    )

    show_tcp_checkbox = server.gui.add_checkbox(
        "Show TCP trajectory",
        initial_value=True,
    )

    current_frame = {"idx": -1}
    robot_handle = {"handle": None}
    tcp_current_handle = {"handle": None}

    def draw_frame(frame_idx: int):
        frame_idx = int(frame_idx)

        if robot_handle["handle"] is not None:
            robot_handle["handle"].remove()

        if tcp_current_handle["handle"] is not None:
            tcp_current_handle["handle"].remove()

        robot_points = robot_points_traj[frame_idx]

        robot_colors = np.zeros((len(robot_points), 3), dtype=np.uint8)
        robot_colors[:, 0] = 255
        robot_colors[:, 1] = 40
        robot_colors[:, 2] = 40

        robot_handle["handle"] = server.scene.add_point_cloud(
            name="/robot_gripper_current",
            points=robot_points,
            colors=robot_colors,
            point_size=float(point_size_slider.value),
        )

        tcp_current = tcp_traj[frame_idx:frame_idx + 1]

        tcp_current_colors = np.zeros((1, 3), dtype=np.uint8)
        tcp_current_colors[:, 0] = 255
        tcp_current_colors[:, 1] = 255
        tcp_current_colors[:, 2] = 0

        tcp_current_handle["handle"] = server.scene.add_point_cloud(
            name="/tcp_current",
            points=tcp_current,
            colors=tcp_current_colors,
            point_size=0.035,
        )

        current_frame["idx"] = frame_idx

        print(
            f"Frame {frame_idx:02d} | "
            f"TCP = {tcp_traj[frame_idx]}",
            flush=True,
        )

    @frame_slider.on_update
    def _(_event):
        draw_frame(int(frame_slider.value))

    @point_size_slider.on_update
    def _(_event):
        draw_frame(int(frame_slider.value))

    @show_tcp_checkbox.on_update
    def _(_event):
        # 简单处理：隐藏时把 TCP 轨迹点缩到空数组
        if show_tcp_checkbox.value:
            server.scene.add_point_cloud(
                name="/tcp_traj_all",
                points=tcp_traj,
                colors=tcp_colors,
                point_size=0.018,
            )
        else:
            server.scene.add_point_cloud(
                name="/tcp_traj_all",
                points=np.zeros((0, 3), dtype=np.float32),
                colors=np.zeros((0, 3), dtype=np.uint8),
                point_size=0.018,
            )

    draw_frame(0)

    print("=" * 80)
    print(f"Viser running on port {PORT}.")
    print("Forward port 8080 in VS Code, then open it in browser.")
    print("Use the Frame slider to inspect motion frame-by-frame.")
    print("Press Ctrl+C to stop.")
    print("=" * 80)

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
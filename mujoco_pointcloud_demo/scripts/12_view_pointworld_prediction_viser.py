from pathlib import Path
import time

import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

PRED_NPZ = OUT / "custom_mujoco_pointworld_prediction.npz"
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


def to_uint8_colors(colors):
    colors = np.asarray(colors)
    if colors.dtype == np.uint8:
        return colors
    if colors.max() <= 1.5:
        colors = colors * 255.0
    return colors.clip(0, 255).astype(np.uint8)


def make_motion_colors(displacement, threshold):
    """
    displacement 大于 threshold 的点用黄色高亮，其余用灰色。
    """
    colors = np.zeros((displacement.shape[0], 3), dtype=np.uint8)
    moving = displacement >= threshold

    colors[~moving] = np.array([120, 120, 120], dtype=np.uint8)
    colors[moving] = np.array([255, 220, 0], dtype=np.uint8)

    return colors, moving


def make_robot_color(t, T, N):
    alpha = t / max(T - 1, 1)
    color = np.array([
        int(255 * (1.0 - alpha)),
        30,
        int(255 * alpha),
    ], dtype=np.uint8)
    return np.tile(color[None, :], (N, 1))


def build_track_segments(traj, indices):
    """
    traj: (T, N, 3)
    indices: selected point indices
    return line segment points: (num_segments, 2, 3)
    """
    T = traj.shape[0]
    segs = []
    for idx in indices:
        pts = traj[:, idx, :]
        for t in range(T - 1):
            segs.append([pts[t], pts[t + 1]])
    if len(segs) == 0:
        return np.zeros((0, 2, 3), dtype=np.float32)
    return np.asarray(segs, dtype=np.float32)


def build_track_colors(num_segments, color):
    """
    Viser add_line_segments expects colors with shape (num_segments, 2, 3),
    corresponding to the two endpoints of each segment.
    """
    color = np.asarray(color, dtype=np.uint8)
    colors = np.tile(color[None, None, :], (num_segments, 2, 1))
    return colors


def safe_add_line_segments(server, name, points, colors, line_width=2.0, visible=True):
    """
    Viser versions sometimes differ slightly. This wrapper keeps the script robust.
    """
    try:
        server.scene.add_line_segments(
            name=name,
            points=points,
            colors=colors,
            line_width=line_width,
            visible=visible,
        )
    except TypeError:
        try:
            server.scene.add_line_segments(
                name=name,
                points=points,
                colors=colors,
                line_width=line_width,
            )
        except Exception as exc:
            print(f"[WARN] Failed to add line segments {name}: {repr(exc)}")
    except Exception as exc:
        print(f"[WARN] Failed to add line segments {name}: {repr(exc)}")


def summarize(name, points):
    print(f"\n[{name}]")
    print("  shape:", points.shape)
    print("  min xyz:", points.min(axis=0).tolist())
    print("  max xyz:", points.max(axis=0).tolist())
    print("  mean xyz:", points.mean(axis=0).tolist())


def main():
    if not PRED_NPZ.exists():
        raise FileNotFoundError(PRED_NPZ)

    data = np.load(PRED_NPZ, allow_pickle=True)

    scene_points = data["scene_points"].astype(np.float32)
    scene_colors = to_uint8_colors(data["scene_colors"])
    robot_points_traj = data["robot_points_traj"].astype(np.float32)
    pred_scene_points_traj = data["pred_scene_points_traj"].astype(np.float32)

    confidence = data["confidence"].astype(np.float32) if "confidence" in data.files else None

    T, Ns, _ = pred_scene_points_traj.shape
    Tr, Nr, _ = robot_points_traj.shape

    assert T == Tr, f"scene T={T}, robot T={Tr}"

    disp_final = np.linalg.norm(pred_scene_points_traj[-1] - pred_scene_points_traj[0], axis=1)
    disp_p95 = float(np.percentile(disp_final, 95))
    disp_p99 = float(np.percentile(disp_final, 99))

    print("PRED_NPZ:", PRED_NPZ)
    summarize("input scene_points", scene_points)
    summarize("pred scene frame0", pred_scene_points_traj[0])
    summarize("pred scene frame10", pred_scene_points_traj[-1])
    summarize("robot frame0", robot_points_traj[0])
    summarize("robot frame10", robot_points_traj[-1])

    print("\n[final displacement]")
    print("  min/max/mean:", float(disp_final.min()), float(disp_final.max()), float(disp_final.mean()))
    print("  p50/p95/p99:", np.percentile(disp_final, [50, 95, 99]).tolist())

    if confidence is not None:
        print("\n[confidence]")
        print("  shape:", confidence.shape)
        print("  min/max/mean:", float(confidence.min()), float(confidence.max()), float(confidence.mean()))

    server = viser.ViserServer(port=PORT)

    print()
    print(f"Viser server started: http://127.0.0.1:{PORT}")
    print("红轴 = base +X, 绿轴 = base +Y, 蓝轴 = base +Z")
    print("拖动 frame 可以看 PointWorld 预测的场景点云轨迹。")

    axis_pts, axis_cols = make_axis_points()
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 原始输入场景，作为淡参考
    ref_colors = (scene_colors.astype(np.float32) * 0.45).clip(0, 255).astype(np.uint8)
    server.scene.add_point_cloud(
        name="/input_scene_reference",
        points=scene_points,
        colors=ref_colors,
        point_size=0.003,
        visible=True,
    )

    # 当前帧预测场景
    server.scene.add_point_cloud(
        name="/pred_scene_current",
        points=pred_scene_points_traj[0],
        colors=scene_colors,
        point_size=0.006,
        visible=True,
    )

    # 运动高亮点
    motion_colors, moving_mask = make_motion_colors(disp_final, disp_p95)
    server.scene.add_point_cloud(
        name="/motion_highlight_top5",
        points=pred_scene_points_traj[-1],
        colors=motion_colors,
        point_size=0.012,
        visible=False,
    )

    # 机器人当前帧
    robot_colors = make_robot_color(0, T, Nr)
    server.scene.add_point_cloud(
        name="/robot_current",
        points=robot_points_traj[0],
        colors=robot_colors,
        point_size=0.025,
        visible=True,
    )

    # robot frame0/frame10 对照
    red = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (Nr, 1))
    blue = np.tile(np.array([[0, 80, 255]], dtype=np.uint8), (Nr, 1))

    server.scene.add_point_cloud(
        name="/robot_frame0_red",
        points=robot_points_traj[0],
        colors=red,
        point_size=0.016,
        visible=False,
    )
    server.scene.add_point_cloud(
        name="/robot_frame10_blue",
        points=robot_points_traj[-1],
        colors=blue,
        point_size=0.016,
        visible=False,
    )

    # scene frame0/frame10 对照
    green = np.tile(np.array([[0, 255, 120]], dtype=np.uint8), (Ns, 1))
    magenta = np.tile(np.array([[255, 0, 255]], dtype=np.uint8), (Ns, 1))

    # 为了不太卡，对照帧下采样显示
    rng = np.random.default_rng(0)
    idx_vis = rng.choice(Ns, size=min(5000, Ns), replace=False)

    # 选出移动最大的场景点，用于黄色高亮和轨迹线
    top5_threshold = float(np.percentile(disp_final, 95))
    top1_threshold = float(np.percentile(disp_final, 99))

    moving_top5_idx = np.where(disp_final >= top5_threshold)[0]
    moving_top1_idx = np.where(disp_final >= top1_threshold)[0]

    # 轨迹线不要太多，否则浏览器会卡；从 top5 里取最多 260 个点画轨迹
    if moving_top5_idx.size > 260:
        track_scene_idx = rng.choice(moving_top5_idx, size=260, replace=False)
    else:
        track_scene_idx = moving_top5_idx

    # top1 黄色点更醒目
    if moving_top1_idx.size > 600:
        yellow_point_idx = rng.choice(moving_top1_idx, size=600, replace=False)
    else:
        yellow_point_idx = moving_top1_idx

    print("\n[motion visualization]")
    print("  top5 threshold:", top5_threshold, "num:", int(moving_top5_idx.size))
    print("  top1 threshold:", top1_threshold, "num:", int(moving_top1_idx.size))
    print("  scene track lines selected points:", int(track_scene_idx.size))
    print("  yellow points selected:", int(yellow_point_idx.size))

    scene_track_segments = build_track_segments(pred_scene_points_traj, track_scene_idx)
    scene_track_colors = build_track_colors(scene_track_segments.shape[0], [255, 170, 0])

    # 机械臂轨迹线也采样一部分点
    robot_track_idx = np.arange(Nr)
    if robot_track_idx.size > 120:
        robot_track_idx = rng.choice(robot_track_idx, size=120, replace=False)
    robot_track_segments = build_track_segments(robot_points_traj, robot_track_idx)
    robot_track_colors = build_track_colors(robot_track_segments.shape[0], [0, 220, 255])

    server.scene.add_point_cloud(
        name="/scene_frame0_green",
        points=pred_scene_points_traj[0, idx_vis],
        colors=green[idx_vis],
        point_size=0.008,
        visible=False,
    )
    server.scene.add_point_cloud(
        name="/scene_frame10_magenta",
        points=pred_scene_points_traj[-1, idx_vis],
        colors=magenta[idx_vis],
        point_size=0.008,
        visible=False,
    )

    # 黄色：最终位移 top 1% 场景点，默认显示，确保能看见
    yellow = np.tile(np.array([[255, 230, 0]], dtype=np.uint8), (yellow_point_idx.size, 1))
    server.scene.add_point_cloud(
        name="/scene_top_moved_yellow_points",
        points=pred_scene_points_traj[-1, yellow_point_idx],
        colors=yellow,
        point_size=0.025,
        visible=True,
    )

    # 橙色：PointWorld 预测的场景点运动轨迹线
    safe_add_line_segments(
        server,
        name="/scene_motion_tracks_orange",
        points=scene_track_segments,
        colors=scene_track_colors,
        line_width=3.0,
        visible=True,
    )

    # 青色：机械臂点云运动轨迹线
    safe_add_line_segments(
        server,
        name="/robot_motion_tracks_cyan",
        points=robot_track_segments,
        colors=robot_track_colors,
        line_width=2.0,
        visible=True,
    )

    # GUI
    frame_slider = server.gui.add_slider(
        "frame",
        min=0,
        max=T - 1,
        step=1,
        initial_value=0,
    )

    show_input_ref = server.gui.add_checkbox(
        "show input scene reference",
        initial_value=True,
    )

    show_robot = server.gui.add_checkbox(
        "show robot current",
        initial_value=True,
    )

    show_robot_0_10 = server.gui.add_checkbox(
        "show robot frame0/frame10",
        initial_value=False,
    )

    show_scene_0_10 = server.gui.add_checkbox(
        "show predicted scene frame0/frame10",
        initial_value=False,
    )

    show_motion = server.gui.add_checkbox(
        "show top 5% moved points at final frame",
        initial_value=True,
    )

    show_yellow_points = server.gui.add_checkbox(
        "show yellow top moved points",
        initial_value=True,
    )

    show_scene_tracks = server.gui.add_checkbox(
        "show orange scene motion tracks",
        initial_value=True,
    )

    show_robot_tracks = server.gui.add_checkbox(
        "show cyan robot motion tracks",
        initial_value=True,
    )

    scene_size = server.gui.add_slider(
        "pred scene point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.006,
    )

    robot_size = server.gui.add_slider(
        "robot point size",
        min=0.005,
        max=0.06,
        step=0.001,
        initial_value=0.025,
    )

    def update_current_frame():
        t = int(frame_slider.value)

        server.scene.add_point_cloud(
            name="/pred_scene_current",
            points=pred_scene_points_traj[t],
            colors=scene_colors,
            point_size=float(scene_size.value),
            visible=True,
        )

        if show_robot.value:
            robot_colors = make_robot_color(t, T, Nr)
            server.scene.add_point_cloud(
                name="/robot_current",
                points=robot_points_traj[t],
                colors=robot_colors,
                point_size=float(robot_size.value),
                visible=True,
            )

        # motion highlight 跟着当前帧走。
        # 注意：这里只画移动最大的点，不再把非移动点画成灰色，
        # 否则会覆盖彩色场景点云，拖动 frame 后整片变灰。
        if moving_top5_idx.size > 0:
            top5_colors = np.tile(
                np.array([[255, 230, 0]], dtype=np.uint8),
                (moving_top5_idx.size, 1),
            )
            server.scene.add_point_cloud(
                name="/motion_highlight_top5",
                points=pred_scene_points_traj[t, moving_top5_idx],
                colors=top5_colors,
                point_size=0.018,
                visible=show_motion.value,
            )

        if yellow_point_idx.size > 0:
            yellow = np.tile(
                np.array([[255, 230, 0]], dtype=np.uint8),
                (yellow_point_idx.size, 1),
            )
            server.scene.add_point_cloud(
                name="/scene_top_moved_yellow_points",
                points=pred_scene_points_traj[t, yellow_point_idx],
                colors=yellow,
                point_size=0.025,
                visible=show_yellow_points.value,
            )

    @frame_slider.on_update
    def _(_event):
        update_current_frame()

    @scene_size.on_update
    def _(_event):
        update_current_frame()

    @robot_size.on_update
    def _(_event):
        update_current_frame()

    @show_input_ref.on_update
    def _(_event):
        server.scene.add_point_cloud(
            name="/input_scene_reference",
            points=scene_points,
            colors=ref_colors,
            point_size=0.003,
            visible=show_input_ref.value,
        )

    @show_robot.on_update
    def _(_event):
        update_current_frame()

    @show_robot_0_10.on_update
    def _(_event):
        server.scene.add_point_cloud(
            name="/robot_frame0_red",
            points=robot_points_traj[0],
            colors=red,
            point_size=0.016,
            visible=show_robot_0_10.value,
        )
        server.scene.add_point_cloud(
            name="/robot_frame10_blue",
            points=robot_points_traj[-1],
            colors=blue,
            point_size=0.016,
            visible=show_robot_0_10.value,
        )

    @show_scene_0_10.on_update
    def _(_event):
        server.scene.add_point_cloud(
            name="/scene_frame0_green",
            points=pred_scene_points_traj[0, idx_vis],
            colors=green[idx_vis],
            point_size=0.008,
            visible=show_scene_0_10.value,
        )
        server.scene.add_point_cloud(
            name="/scene_frame10_magenta",
            points=pred_scene_points_traj[-1, idx_vis],
            colors=magenta[idx_vis],
            point_size=0.008,
            visible=show_scene_0_10.value,
        )

    @show_motion.on_update
    def _(_event):
        update_current_frame()

    @show_yellow_points.on_update
    def _(_event):
        yellow = np.tile(np.array([[255, 230, 0]], dtype=np.uint8), (yellow_point_idx.size, 1))
        server.scene.add_point_cloud(
            name="/scene_top_moved_yellow_points",
            points=pred_scene_points_traj[-1, yellow_point_idx],
            colors=yellow,
            point_size=0.025,
            visible=show_yellow_points.value,
        )

    @show_scene_tracks.on_update
    def _(_event):
        safe_add_line_segments(
            server,
            name="/scene_motion_tracks_orange",
            points=scene_track_segments,
            colors=scene_track_colors,
            line_width=3.0,
            visible=show_scene_tracks.value,
        )

    @show_robot_tracks.on_update
    def _(_event):
        safe_add_line_segments(
            server,
            name="/robot_motion_tracks_cyan",
            points=robot_track_segments,
            colors=robot_track_colors,
            line_width=2.0,
            visible=show_robot_tracks.value,
        )

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

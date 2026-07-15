from pathlib import Path
import time
import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PRED_NPZ = OUT / "custom_mujoco_pointworld_prediction.npz"

PORT = 8091

# 只用于可视化放大，不改变真实预测结果
SCENE_MOTION_VIS_SCALE = 6.0


def to_uint8_colors(colors):
    colors = np.asarray(colors)
    if colors.dtype == np.uint8:
        return colors
    if colors.max() <= 1.5:
        colors = colors * 255.0
    return colors.clip(0, 255).astype(np.uint8)


def make_axis_points(length=0.45, n=80):
    xs = np.linspace(0, length, n)
    z = np.zeros_like(xs)

    x_axis = np.stack([xs, z, z], axis=1)
    y_axis = np.stack([z, xs, z], axis=1)
    z_axis = np.stack([z, z, xs], axis=1)

    pts = np.concatenate([x_axis, y_axis, z_axis], axis=0).astype(np.float32)
    cols = np.concatenate([
        np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (n, 1)),
        np.tile(np.array([[0, 255, 0]], dtype=np.uint8), (n, 1)),
        np.tile(np.array([[0, 0, 255]], dtype=np.uint8), (n, 1)),
    ], axis=0)
    return pts, cols


def make_robot_color(t, T, N):
    a = t / max(T - 1, 1)
    c = np.array([
        int(255 * (1 - a)),
        30,
        int(255 * a),
    ], dtype=np.uint8)
    return np.tile(c[None, :], (N, 1))


def scale_scene_traj_for_display(pred_scene_points_traj, scale):
    """
    只放大 frame0 到每一帧的相对运动。
    frame0 不变，frame t = frame0 + scale * (frame_t - frame0)
    """
    p0 = pred_scene_points_traj[0:1]
    return p0 + scale * (pred_scene_points_traj - p0)


def build_interpolated_track_cloud(traj, indices, samples_per_segment=8):
    """
    用点云模拟轨迹线，避免 Viser line_segments 兼容问题。

    traj: (T, N, 3)
    indices: selected point indices
    return: (M, 3)
    """
    T = traj.shape[0]
    all_pts = []

    for idx in indices:
        pts = traj[:, idx, :]  # (T, 3)
        for t in range(T - 1):
            a = pts[t]
            b = pts[t + 1]
            for k in range(samples_per_segment):
                r = k / float(samples_per_segment)
                all_pts.append((1 - r) * a + r * b)
        all_pts.append(pts[-1])

    if len(all_pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    return np.asarray(all_pts, dtype=np.float32)


def summarize(name, pts):
    print(f"\n[{name}]")
    print("  shape:", pts.shape)
    print("  min:", pts.min(axis=0).tolist())
    print("  max:", pts.max(axis=0).tolist())
    print("  mean:", pts.mean(axis=0).tolist())


def main():
    if not PRED_NPZ.exists():
        raise FileNotFoundError(PRED_NPZ)

    data = np.load(PRED_NPZ, allow_pickle=True)

    scene_points = data["scene_points"].astype(np.float32)
    scene_colors = to_uint8_colors(data["scene_colors"])
    robot_points_traj = data["robot_points_traj"].astype(np.float32)
    pred_scene_points_traj = data["pred_scene_points_traj"].astype(np.float32)

    T, Ns, _ = pred_scene_points_traj.shape
    _, Nr, _ = robot_points_traj.shape

    disp = np.linalg.norm(pred_scene_points_traj[-1] - pred_scene_points_traj[0], axis=1)

    p95 = float(np.percentile(disp, 95))
    p99 = float(np.percentile(disp, 99))

    top5_idx = np.where(disp >= p95)[0]
    top1_idx = np.where(disp >= p99)[0]

    rng = np.random.default_rng(0)

    # 场景轨迹点不要太多，避免浏览器卡
    if top5_idx.size > 350:
        scene_track_idx = rng.choice(top5_idx, size=350, replace=False)
    else:
        scene_track_idx = top5_idx

    if top1_idx.size > 800:
        yellow_idx = rng.choice(top1_idx, size=800, replace=False)
    else:
        yellow_idx = top1_idx

    robot_track_idx = np.arange(Nr)
    if robot_track_idx.size > 140:
        robot_track_idx = rng.choice(robot_track_idx, size=140, replace=False)

    pred_scene_vis_traj = scale_scene_traj_for_display(
        pred_scene_points_traj,
        SCENE_MOTION_VIS_SCALE,
    )

    scene_track_cloud = build_interpolated_track_cloud(
        pred_scene_vis_traj,
        scene_track_idx,
        samples_per_segment=10,
    )

    robot_track_cloud = build_interpolated_track_cloud(
        robot_points_traj,
        robot_track_idx,
        samples_per_segment=10,
    )

    orange = np.tile(np.array([[255, 160, 0]], dtype=np.uint8), (scene_track_cloud.shape[0], 1))
    cyan = np.tile(np.array([[0, 220, 255]], dtype=np.uint8), (robot_track_cloud.shape[0], 1))

    print("PRED_NPZ:", PRED_NPZ)
    print("SCENE_MOTION_VIS_SCALE:", SCENE_MOTION_VIS_SCALE)

    summarize("pred scene frame0 actual", pred_scene_points_traj[0])
    summarize("pred scene frame10 actual", pred_scene_points_traj[-1])
    summarize("pred scene frame10 visual-scaled", pred_scene_vis_traj[-1])
    summarize("robot frame0", robot_points_traj[0])
    summarize("robot frame10", robot_points_traj[-1])

    print("\n[scene final displacement actual]")
    print("  min/max/mean:", float(disp.min()), float(disp.max()), float(disp.mean()))
    print("  p50/p95/p99:", np.percentile(disp, [50, 95, 99]).tolist())
    print("  top5 num:", int(top5_idx.size))
    print("  top1 num:", int(top1_idx.size))
    print("  scene track selected:", int(scene_track_idx.size))
    print("  yellow selected:", int(yellow_idx.size))
    print("  scene_track_cloud:", scene_track_cloud.shape)
    print("  robot_track_cloud:", robot_track_cloud.shape)

    server = viser.ViserServer(port=PORT)
    print(f"\nViser server: http://127.0.0.1:{PORT}")
    print("橙色点串 = PointWorld 预测场景轨迹，已放大显示")
    print("青色点串 = 机械臂点云轨迹")
    print("黄色点 = 最终位移 top 1% 的场景点，位置随 frame 更新，也已放大显示")

    axis_pts, axis_cols = make_axis_points()
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 输入原始场景参考，稍微变暗
    ref_colors = (scene_colors.astype(np.float32) * 0.45).clip(0, 255).astype(np.uint8)
    server.scene.add_point_cloud(
        name="/input_scene_reference",
        points=scene_points,
        colors=ref_colors,
        point_size=0.003,
        visible=True,
    )

    # 橙色：PointWorld 场景预测轨迹，点云模拟线
    server.scene.add_point_cloud(
        name="/orange_scene_motion_tracks_scaled",
        points=scene_track_cloud,
        colors=orange,
        point_size=0.012,
        visible=True,
    )

    # 青色：机械臂点云轨迹，点云模拟线
    server.scene.add_point_cloud(
        name="/cyan_robot_motion_tracks",
        points=robot_track_cloud,
        colors=cyan,
        point_size=0.012,
        visible=True,
    )

    # 当前帧对象
    server.scene.add_point_cloud(
        name="/pred_scene_current_actual",
        points=pred_scene_points_traj[0],
        colors=scene_colors,
        point_size=0.005,
        visible=True,
    )

    server.scene.add_point_cloud(
        name="/robot_current",
        points=robot_points_traj[0],
        colors=make_robot_color(0, T, Nr),
        point_size=0.025,
        visible=True,
    )

    yellow_colors = np.tile(np.array([[255, 240, 0]], dtype=np.uint8), (yellow_idx.size, 1))
    server.scene.add_point_cloud(
        name="/yellow_top_moved_current_scaled",
        points=pred_scene_vis_traj[0, yellow_idx],
        colors=yellow_colors,
        point_size=0.035,
        visible=True,
    )

    # 起止对照
    red = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (Nr, 1))
    blue = np.tile(np.array([[0, 80, 255]], dtype=np.uint8), (Nr, 1))

    server.scene.add_point_cloud(
        name="/robot_frame0_red",
        points=robot_points_traj[0],
        colors=red,
        point_size=0.014,
        visible=True,
    )
    server.scene.add_point_cloud(
        name="/robot_frame10_blue",
        points=robot_points_traj[-1],
        colors=blue,
        point_size=0.014,
        visible=True,
    )

    frame_slider = server.gui.add_slider(
        "frame",
        min=0,
        max=T - 1,
        step=1,
        initial_value=0,
    )

    scene_point_size = server.gui.add_slider(
        "actual scene point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.005,
    )

    robot_point_size = server.gui.add_slider(
        "robot point size",
        min=0.005,
        max=0.06,
        step=0.001,
        initial_value=0.025,
    )

    def redraw_current():
        t = int(frame_slider.value)

        server.scene.add_point_cloud(
            name="/pred_scene_current_actual",
            points=pred_scene_points_traj[t],
            colors=scene_colors,
            point_size=float(scene_point_size.value),
            visible=True,
        )

        server.scene.add_point_cloud(
            name="/robot_current",
            points=robot_points_traj[t],
            colors=make_robot_color(t, T, Nr),
            point_size=float(robot_point_size.value),
            visible=True,
        )

        server.scene.add_point_cloud(
            name="/yellow_top_moved_current_scaled",
            points=pred_scene_vis_traj[t, yellow_idx],
            colors=yellow_colors,
            point_size=0.035,
            visible=True,
        )

    @frame_slider.on_update
    def _(_event):
        redraw_current()

    @scene_point_size.on_update
    def _(_event):
        redraw_current()

    @robot_point_size.on_update
    def _(_event):
        redraw_current()

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

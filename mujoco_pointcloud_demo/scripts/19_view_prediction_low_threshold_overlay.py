from pathlib import Path
import time
import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PRED_NPZ = OUT / "custom_mujoco_pointworld_prediction.npz"

PORT = 8093

# 不做运动缩放
VIS_SCALE = 1.0

# 默认显示 top 20% moved points
DEFAULT_PERCENTILE = 80

# 轨迹最多选多少个点，避免浏览器卡
MAX_TRACK_POINTS = 500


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


def build_interpolated_track_cloud(traj, indices, samples_per_segment=8):
    """
    用点云模拟轨迹线，不依赖 line_segments。
    """
    T = traj.shape[0]
    all_pts = []

    for idx in indices:
        pts = traj[:, idx, :]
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


def build_robot_track_cloud(robot_traj, max_points=120, samples_per_segment=8):
    T, Nr, _ = robot_traj.shape
    rng = np.random.default_rng(1)

    idx = np.arange(Nr)
    if len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)

    return build_interpolated_track_cloud(robot_traj, idx, samples_per_segment=samples_per_segment)


def summarize_selection(name, scene, disp, idx):
    print(f"\n[{name}]")
    print("  count:", len(idx))
    if len(idx) == 0:
        return
    pts = scene[idx]
    dd = disp[idx]
    print("  xyz min:", pts.min(axis=0).tolist())
    print("  xyz max:", pts.max(axis=0).tolist())
    print("  xyz mean:", pts.mean(axis=0).tolist())
    print("  disp mean/max:", float(dd.mean()), float(dd.max()))
    print("  disp p50/p95/p99:", np.percentile(dd, [50, 95, 99]).tolist())


def main():
    if not PRED_NPZ.exists():
        raise FileNotFoundError(PRED_NPZ)

    data = np.load(PRED_NPZ, allow_pickle=True)

    scene_points = data["scene_points"].astype(np.float32)
    scene_colors = to_uint8_colors(data["scene_colors"])
    pred_scene_points_traj = data["pred_scene_points_traj"].astype(np.float32)
    robot_points_traj = data["robot_points_traj"].astype(np.float32)

    T, Ns, _ = pred_scene_points_traj.shape
    _, Nr, _ = robot_points_traj.shape

    pred_scene_vis = pred_scene_points_traj[0:1] + VIS_SCALE * (
        pred_scene_points_traj - pred_scene_points_traj[0:1]
    )

    disp = np.linalg.norm(pred_scene_points_traj[-1] - pred_scene_points_traj[0], axis=1)

    print("PRED_NPZ:", PRED_NPZ)
    print("VIS_SCALE:", VIS_SCALE)
    print("scene:", scene_points.shape)
    print("pred_scene_points_traj:", pred_scene_points_traj.shape)
    print("robot_points_traj:", robot_points_traj.shape)

    print("\n[all displacement]")
    print("  min/max/mean:", float(disp.min()), float(disp.max()), float(disp.mean()))
    print("  p50/p70/p80/p90/p95/p99:", np.percentile(disp, [50, 70, 80, 90, 95, 99]).tolist())

    rng = np.random.default_rng(0)

    def select_by_percentile(pct):
        th = np.percentile(disp, pct)
        idx = np.where(disp >= th)[0]
        return float(th), idx

    th0, idx0 = select_by_percentile(DEFAULT_PERCENTILE)
    summarize_selection(f"initial top {100 - DEFAULT_PERCENTILE:.0f}% moved", scene_points, disp, idx0)

    server = viser.ViserServer(port=PORT)

    print(f"\nViser server: http://127.0.0.1:{PORT}")
    print("原始彩色点云保留。黄色点 = 当前阈值以上的预测移动点。橙色点串 = 这些点的预测轨迹。")
    print("不做运动缩放。")

    axis_pts, axis_cols = make_axis_points()
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 原始彩色场景，保留层次
    server.scene.add_point_cloud(
        name="/rgb_scene_reference",
        points=scene_points,
        colors=scene_colors,
        point_size=0.004,
        visible=True,
    )

    # 机器人轨迹点串，青色
    robot_track_cloud = build_robot_track_cloud(robot_points_traj)
    cyan = np.tile(np.array([[0, 220, 255]], dtype=np.uint8), (robot_track_cloud.shape[0], 1))
    server.scene.add_point_cloud(
        name="/cyan_robot_motion_track",
        points=robot_track_cloud,
        colors=cyan,
        point_size=0.010,
        visible=True,
    )

    # 当前机器人点云
    server.scene.add_point_cloud(
        name="/robot_current",
        points=robot_points_traj[0],
        colors=make_robot_color(0, T, Nr),
        point_size=0.026,
        visible=True,
    )

    frame_slider = server.gui.add_slider(
        "frame",
        min=0,
        max=T - 1,
        step=1,
        initial_value=0,
    )

    percentile_slider = server.gui.add_slider(
        "moved threshold percentile",
        min=50,
        max=99,
        step=1,
        initial_value=DEFAULT_PERCENTILE,
    )

    rgb_size_slider = server.gui.add_slider(
        "RGB scene point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.004,
    )

    selected_size_slider = server.gui.add_slider(
        "yellow selected point size",
        min=0.005,
        max=0.06,
        step=0.001,
        initial_value=0.028,
    )

    track_size_slider = server.gui.add_slider(
        "orange track point size",
        min=0.003,
        max=0.04,
        step=0.001,
        initial_value=0.012,
    )

    cyan_track_size_slider = server.gui.add_slider(
        "cyan robot track point size",
        min=0.003,
        max=0.05,
        step=0.001,
        initial_value=0.010,
    )

    robot_size_slider = server.gui.add_slider(
        "robot point size",
        min=0.005,
        max=0.06,
        step=0.001,
        initial_value=0.026,
    )

    def get_selected_indices():
        pct = int(percentile_slider.value)
        th, idx = select_by_percentile(pct)

        if len(idx) > MAX_TRACK_POINTS:
            idx_track = rng.choice(idx, size=MAX_TRACK_POINTS, replace=False)
        else:
            idx_track = idx

        return pct, th, idx, idx_track

    def redraw():
        t = int(frame_slider.value)
        pct, th, idx, idx_track = get_selected_indices()

        # 保持 RGB 场景在当前预测帧位置，但仍用原 RGB 颜色
        server.scene.add_point_cloud(
            name="/rgb_scene_reference",
            points=pred_scene_vis[t],
            colors=scene_colors,
            point_size=float(rgb_size_slider.value),
            visible=True,
        )

        # 黄色：当前阈值以上的移动点
        yellow = np.tile(np.array([[255, 235, 0]], dtype=np.uint8), (len(idx), 1))
        server.scene.add_point_cloud(
            name="/yellow_selected_moved_points",
            points=pred_scene_vis[t, idx],
            colors=yellow,
            point_size=float(selected_size_slider.value),
            visible=True,
        )

        # 橙色点串：选中点的完整预测轨迹
        track_cloud = build_interpolated_track_cloud(
            pred_scene_vis,
            idx_track,
            samples_per_segment=8,
        )
        orange = np.tile(np.array([[255, 140, 0]], dtype=np.uint8), (track_cloud.shape[0], 1))
        server.scene.add_point_cloud(
            name="/orange_selected_scene_tracks",
            points=track_cloud,
            colors=orange,
            point_size=float(track_size_slider.value),
            visible=True,
        )

        # 青色点串：机械臂输入轨迹，可以用滑块调粗细
        server.scene.add_point_cloud(
            name="/cyan_robot_motion_track",
            points=robot_track_cloud,
            colors=cyan,
            point_size=float(cyan_track_size_slider.value),
            visible=True,
        )

        # 当前机器人点云
        server.scene.add_point_cloud(
            name="/robot_current",
            points=robot_points_traj[t],
            colors=make_robot_color(t, T, Nr),
            point_size=float(robot_size_slider.value),
            visible=True,
        )

    @frame_slider.on_update
    def _(_event):
        redraw()

    @percentile_slider.on_update
    def _(_event):
        pct, th, idx, idx_track = get_selected_indices()
        print(f"[threshold] percentile={pct}, threshold={th:.6f}, selected={len(idx)}, track_sample={len(idx_track)}")
        redraw()

    @rgb_size_slider.on_update
    def _(_event):
        redraw()

    @selected_size_slider.on_update
    def _(_event):
        redraw()

    @track_size_slider.on_update
    def _(_event):
        redraw()

    @cyan_track_size_slider.on_update
    def _(_event):
        redraw()

    @robot_size_slider.on_update
    def _(_event):
        redraw()

    redraw()

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

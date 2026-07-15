from pathlib import Path
import time
import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PRED_NPZ = OUT / "custom_mujoco_pointworld_prediction.npz"

PORT = 8092

# 不做运动放大
VIS_SCALE = 1.0

# 默认显示最终位移 top 20% 的点
DEFAULT_PERCENTILE = 80

# 轨迹点最多采样多少个，避免浏览器卡
MAX_TRACK_POINTS = 700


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


def make_disp_colors(disp):
    """
    给所有场景点按最终预测位移上色。
    低位移：深蓝/灰蓝
    中位移：绿色/黄色
    高位移：橙红
    """
    d = disp.astype(np.float32)
    p50, p90, p95, p99 = np.percentile(d, [50, 90, 95, 99])
    denom = max(p99, 1e-6)
    x = np.clip(d / denom, 0.0, 1.0)

    colors = np.zeros((len(d), 3), dtype=np.uint8)

    # 简单 heatmap: blue -> cyan -> yellow -> red
    colors[:, 0] = np.clip(255 * np.maximum(0, 2 * x - 0.5), 0, 255).astype(np.uint8)
    colors[:, 1] = np.clip(255 * (1 - np.abs(2 * x - 1)), 0, 255).astype(np.uint8)
    colors[:, 2] = np.clip(255 * np.maximum(0, 1.0 - 2 * x), 0, 255).astype(np.uint8)

    return colors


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


def summarize_selection(name, scene, disp, idx):
    if len(idx) == 0:
        print(f"\n[{name}] empty")
        return
    pts = scene[idx]
    dd = disp[idx]
    print(f"\n[{name}]")
    print("  count:", len(idx))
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
    confidence = data["confidence"].astype(np.float32) if "confidence" in data.files else None

    T, Ns, _ = pred_scene_points_traj.shape
    _, Nr, _ = robot_points_traj.shape

    # 不缩放，保留真实预测尺度
    pred_scene_vis = pred_scene_points_traj[0:1] + VIS_SCALE * (
        pred_scene_points_traj - pred_scene_points_traj[0:1]
    )

    disp = np.linalg.norm(pred_scene_points_traj[-1] - pred_scene_points_traj[0], axis=1)
    disp_colors = make_disp_colors(disp)

    print("PRED_NPZ:", PRED_NPZ)
    print("VIS_SCALE:", VIS_SCALE)
    print("scene:", scene_points.shape)
    print("pred_scene_points_traj:", pred_scene_points_traj.shape)
    print("robot_points_traj:", robot_points_traj.shape)

    print("\n[all displacement]")
    print("  min/max/mean:", float(disp.min()), float(disp.max()), float(disp.mean()))
    print("  p50/p70/p80/p90/p95/p99:", np.percentile(disp, [50, 70, 80, 90, 95, 99]).tolist())

    if confidence is not None:
        conf_final = confidence[-1]
        print("\n[confidence final]")
        print("  min/max/mean:", float(conf_final.min()), float(conf_final.max()), float(conf_final.mean()))
        print("  p10/p50/p90/p99:", np.percentile(conf_final, [10, 50, 90, 99]).tolist())

    rng = np.random.default_rng(0)

    def select_by_percentile(pct):
        th = np.percentile(disp, pct)
        idx = np.where(disp >= th)[0]
        return th, idx

    th0, idx0 = select_by_percentile(DEFAULT_PERCENTILE)
    summarize_selection(f"initial top {100 - DEFAULT_PERCENTILE:.0f}% moved", scene_points, disp, idx0)

    server = viser.ViserServer(port=PORT)
    print(f"\nViser server: http://127.0.0.1:{PORT}")
    print("这个脚本不缩放轨迹。颜色表示最终预测位移：蓝色小，黄色/红色大。")
    print("默认展示 top 20% moved points，而不是 top 1%/5%。")

    axis_pts, axis_cols = make_axis_points()
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 原始 RGB 参考
    ref_colors = (scene_colors.astype(np.float32) * 0.35).clip(0, 255).astype(np.uint8)
    server.scene.add_point_cloud(
        name="/input_scene_reference",
        points=scene_points,
        colors=ref_colors,
        point_size=0.003,
        visible=True,
    )

    # 所有场景点，用最终位移热力图颜色显示
    server.scene.add_point_cloud(
        name="/all_scene_displacement_heatmap",
        points=pred_scene_vis[0],
        colors=disp_colors,
        point_size=0.007,
        visible=True,
    )

    # 当前机器人
    server.scene.add_point_cloud(
        name="/robot_current",
        points=robot_points_traj[0],
        colors=make_robot_color(0, T, Nr),
        point_size=0.024,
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

    scene_size = server.gui.add_slider(
        "scene heatmap point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.007,
    )

    highlight_size = server.gui.add_slider(
        "highlight point size",
        min=0.005,
        max=0.05,
        step=0.001,
        initial_value=0.025,
    )

    robot_size = server.gui.add_slider(
        "robot point size",
        min=0.005,
        max=0.06,
        step=0.001,
        initial_value=0.024,
    )

    def get_selected_indices():
        pct = int(percentile_slider.value)
        th, idx = select_by_percentile(pct)
        if len(idx) > MAX_TRACK_POINTS:
            idx_track = rng.choice(idx, size=MAX_TRACK_POINTS, replace=False)
        else:
            idx_track = idx
        return pct, th, idx, idx_track

    def redraw_selected_tracks():
        pct, th, idx, idx_track = get_selected_indices()
        t = int(frame_slider.value)

        # 高亮当前帧：低阈值选中的所有点，黄色
        yellow = np.tile(np.array([[255, 230, 0]], dtype=np.uint8), (len(idx), 1))
        server.scene.add_point_cloud(
            name="/selected_moved_points_yellow",
            points=pred_scene_vis[t, idx],
            colors=yellow,
            point_size=float(highlight_size.value),
            visible=True,
        )

        # 选中点轨迹，用橙色点串模拟线
        track_cloud = build_interpolated_track_cloud(
            pred_scene_vis,
            idx_track,
            samples_per_segment=8,
        )
        orange = np.tile(np.array([[255, 150, 0]], dtype=np.uint8), (track_cloud.shape[0], 1))
        server.scene.add_point_cloud(
            name="/selected_scene_tracks_orange",
            points=track_cloud,
            colors=orange,
            point_size=0.012,
            visible=True,
        )

    def redraw_current():
        t = int(frame_slider.value)

        server.scene.add_point_cloud(
            name="/all_scene_displacement_heatmap",
            points=pred_scene_vis[t],
            colors=disp_colors,
            point_size=float(scene_size.value),
            visible=True,
        )

        server.scene.add_point_cloud(
            name="/robot_current",
            points=robot_points_traj[t],
            colors=make_robot_color(t, T, Nr),
            point_size=float(robot_size.value),
            visible=True,
        )

        redraw_selected_tracks()

    @frame_slider.on_update
    def _(_event):
        redraw_current()

    @percentile_slider.on_update
    def _(_event):
        pct, th, idx, idx_track = get_selected_indices()
        print(f"[threshold update] percentile={pct}, threshold={th:.6f}, selected={len(idx)}, track_sample={len(idx_track)}")
        redraw_current()

    @scene_size.on_update
    def _(_event):
        redraw_current()

    @highlight_size.on_update
    def _(_event):
        redraw_current()

    @robot_size.on_update
    def _(_event):
        redraw_current()

    redraw_current()

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

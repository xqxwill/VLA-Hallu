from pathlib import Path
import time
import json

import numpy as np
import viser


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

PORT = 8080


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


def make_axis_points(length=0.35, n=80):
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


def make_camera_marker(T_base_cam, size=0.12):
    """
    做一个简单的相机坐标轴点云：
    红色：x_cam
    绿色：y_cam
    蓝色：z_cam，也就是镜头朝前方向
    """
    T = np.array(T_base_cam, dtype=np.float64)
    origin = T[:3, 3]
    R = T[:3, :3]

    n = 50
    ts = np.linspace(0, size, n)

    pts = []
    cols = []

    axis_colors = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ]

    for axis_id in range(3):
        direction = R[:, axis_id]
        line = origin[None, :] + ts[:, None] * direction[None, :]
        pts.append(line)
        cols.append(np.tile(np.array(axis_colors[axis_id], dtype=np.uint8), (n, 1)))

    pts = np.concatenate(pts, axis=0).astype(np.float32)
    cols = np.concatenate(cols, axis=0).astype(np.uint8)

    return pts, cols


def downsample(points, colors, max_points=220000, seed=0):
    if points.shape[0] <= max_points:
        return points, colors

    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], max_points, replace=False)
    return points[idx], colors[idx]


def main():
    files = {
        "left": OUT / "cam_left_base_pointcloud_cropped.ply",
        "right": OUT / "cam_right_base_pointcloud_cropped.ply",
        "fused": OUT / "fused_base_pointcloud_cropped.ply",
    }

    clouds = {}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(path)

        points, colors = read_ascii_ply(path)
        points, colors = downsample(points, colors, max_points=220000, seed=0)

        print(name, points.shape, path)
        clouds[name] = (points, colors)

    camera_json = DATA / "camera.json"
    if not camera_json.exists():
        camera_json = DATA / "cameras.json"

    with open(camera_json, "r") as f:
        cam_data = json.load(f)

    server = viser.ViserServer(port=PORT)

    print()
    print(f"Viser server started: http://127.0.0.1:{PORT}")
    print("如果是在 VS Code 远程服务器里，请转发 8080 端口，然后浏览器打开对应地址。")
    print("红轴 = base +X, 绿轴 = base +Y, 蓝轴 = base +Z")
    print("相机 marker 中蓝色轴 = 相机 z_cam，也就是镜头朝前方向。")

    # base 坐标轴
    axis_pts, axis_cols = make_axis_points(length=0.45)
    server.scene.add_point_cloud(
        name="/base_axes_xyz",
        points=axis_pts,
        colors=axis_cols,
        point_size=0.015,
    )

    # 点云
    left_pts, left_cols = clouds["left"]
    right_pts, right_cols = clouds["right"]
    fused_pts, fused_cols = clouds["fused"]

    server.scene.add_point_cloud(
        name="/cam_left_points",
        points=left_pts,
        colors=left_cols,
        point_size=0.003,
        visible=True,
    )

    server.scene.add_point_cloud(
        name="/cam_right_points",
        points=right_pts,
        colors=right_cols,
        point_size=0.003,
        visible=True,
    )

    server.scene.add_point_cloud(
        name="/fused_points",
        points=fused_pts,
        colors=fused_cols,
        point_size=0.0025,
        visible=False,
    )

    # 相机坐标轴 marker
    for cam_name in ["cam_left", "cam_right"]:
        T_base_cam = cam_data["cameras"][cam_name]["extrinsic"]["T_base_cam"]
        cam_pts, cam_cols = make_camera_marker(T_base_cam, size=0.18)
        server.scene.add_point_cloud(
            name=f"/{cam_name}_camera_axes",
            points=cam_pts,
            colors=cam_cols,
            point_size=0.012,
            visible=True,
        )

    # GUI
    show_left = server.gui.add_checkbox("show cam_left", initial_value=True)
    show_right = server.gui.add_checkbox("show cam_right", initial_value=True)
    show_fused = server.gui.add_checkbox("show fused", initial_value=False)
    point_size = server.gui.add_slider(
        "point size",
        min=0.001,
        max=0.02,
        step=0.001,
        initial_value=0.003,
    )

    @show_left.on_update
    def _(_event):
        server.scene.set_visibility("/cam_left_points", show_left.value)

    @show_right.on_update
    def _(_event):
        server.scene.set_visibility("/cam_right_points", show_right.value)

    @show_fused.on_update
    def _(_event):
        server.scene.set_visibility("/fused_points", show_fused.value)

    @point_size.on_update
    def _(_event):
        # 不同 viser 版本对动态改 point_size 支持不完全一致；
        # 如果这里不生效，重启脚本改上面的 point_size 默认值即可。
        pass

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()

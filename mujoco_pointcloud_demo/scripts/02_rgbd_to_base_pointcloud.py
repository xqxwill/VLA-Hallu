import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

CAMERA_JSON = DATA / "camera.json"
if not CAMERA_JSON.exists():
    CAMERA_JSON = DATA / "cameras.json"

# 深度过滤范围，单位 m
Z_MIN = 0.05
Z_MAX = 5.0

# 每个相机最多保存多少点，防止 ply 太大
MAX_POINTS_PER_CAM = 160000

RNG = np.random.default_rng(0)


def load_camera_json():
    with open(CAMERA_JSON, "r") as f:
        return json.load(f)


def write_ply(path, points, colors):
    """
    points: (N, 3), float, meter
    colors: (N, 3), uint8 RGB
    """
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)

    assert points.shape[0] == colors.shape[0]
    assert points.shape[1] == 3
    assert colors.shape[1] == 3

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


def summarize_points(name, points):
    print(f"\n[{name}]")
    print("  num points:", points.shape[0])
    if points.shape[0] == 0:
        return

    print("  min xyz:", points.min(axis=0).tolist())
    print("  max xyz:", points.max(axis=0).tolist())
    print("  mean xyz:", points.mean(axis=0).tolist())
    print("  x p01/p50/p99:", np.percentile(points[:, 0], [1, 50, 99]).tolist())
    print("  y p01/p50/p99:", np.percentile(points[:, 1], [1, 50, 99]).tolist())
    print("  z p01/p50/p99:", np.percentile(points[:, 2], [1, 50, 99]).tolist())


def rgbd_to_points_for_camera(cam_name, cam_info):
    rgb_path = DATA / f"{cam_name}_rgb.png"
    depth_path = DATA / f"{cam_name}_depth.npy"

    if not rgb_path.exists():
        raise FileNotFoundError(rgb_path)
    if not depth_path.exists():
        raise FileNotFoundError(depth_path)

    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    depth = np.load(depth_path).astype(np.float32)

    H, W = depth.shape
    assert rgb.shape[:2] == (H, W), f"{cam_name}: RGB/depth shape mismatch"

    intr = cam_info["intrinsic"]
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])

    T_base_cam = np.array(cam_info["extrinsic"]["T_base_cam"], dtype=np.float64)

    valid = np.isfinite(depth) & (depth > Z_MIN) & (depth < Z_MAX)
    ys, xs = np.where(valid)

    z = depth[ys, xs].astype(np.float64)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy

    points_cam = np.stack([x, y, z], axis=1)
    colors = rgb[ys, xs, :3]

    # 相机坐标 -> base 坐标
    ones = np.ones((points_cam.shape[0], 1), dtype=np.float64)
    points_cam_h = np.concatenate([points_cam, ones], axis=1)
    points_base = (T_base_cam @ points_cam_h.T).T[:, :3]

    if points_base.shape[0] > MAX_POINTS_PER_CAM:
        idx = RNG.choice(points_base.shape[0], MAX_POINTS_PER_CAM, replace=False)
        points_base = points_base[idx]
        colors = colors[idx]

    print(f"\n=== {cam_name} ===")
    print("rgb:", rgb_path)
    print("depth:", depth_path)
    print("depth valid ratio before z filter:", float((np.isfinite(depth) & (depth > 0)).mean()))
    print("depth valid ratio after z filter:", float(valid.mean()))
    print("T_base_cam translation:", T_base_cam[:3, 3].tolist())

    summarize_points(f"{cam_name} base points", points_base)

    out_path = OUT / f"{cam_name}_base_pointcloud.ply"
    write_ply(out_path, points_base, colors)
    print("saved:", out_path)

    return points_base, colors


def main():
    cam_data = load_camera_json()
    cams = cam_data["cameras"]

    all_points = []
    all_colors = []

    for cam_name in ["cam_left", "cam_right"]:
        if cam_name not in cams:
            print(f"[WARN] {cam_name} not found in camera json, skip.")
            continue

        points, colors = rgbd_to_points_for_camera(cam_name, cams[cam_name])
        all_points.append(points)
        all_colors.append(colors)

    if len(all_points) > 0:
        fused_points = np.concatenate(all_points, axis=0)
        fused_colors = np.concatenate(all_colors, axis=0)

        summarize_points("fused base points", fused_points)

        fused_path = OUT / "fused_base_pointcloud.ply"
        write_ply(fused_path, fused_points, fused_colors)
        print("\nsaved fused:", fused_path)

    print("\n[DONE] RGB-D to base pointcloud finished.")


if __name__ == "__main__":
    main()

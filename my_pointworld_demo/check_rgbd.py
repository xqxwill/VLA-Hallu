import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MAX_POINTS = 120000
Z_MIN = 0.15
Z_MAX = 2.5


def write_ply(path, points, colors):
    path = Path(path)
    points = points.astype(np.float32)
    colors = colors.astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


def depth_to_points(depth_m, rgb, intr):
    h, w = depth_m.shape

    u, v = np.meshgrid(np.arange(w), np.arange(h))

    z = depth_m
    valid = np.isfinite(z) & (z > Z_MIN) & (z < Z_MAX)

    x = (u - intr["cx"]) * z / intr["fx"]
    y = (v - intr["cy"]) * z / intr["fy"]

    points = np.stack([x, y, z], axis=-1)
    colors = rgb

    points = points[valid]
    colors = colors[valid]

    if len(points) > MAX_POINTS:
        idx = np.random.choice(len(points), MAX_POINTS, replace=False)
        points = points[idx]
        colors = colors[idx]

    return points, colors


def save_depth_preview(depth_m, out_path):
    valid = np.isfinite(depth_m) & (depth_m > Z_MIN) & (depth_m < Z_MAX)
    if not np.any(valid):
        print(f"[WARN] no valid depth for {out_path}")
        return

    d = depth_m.copy()
    d[~valid] = 0

    lo = np.percentile(d[valid], 2)
    hi = np.percentile(d[valid], 98)
    d_norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    d_img = (d_norm * 255).astype(np.uint8)
    d_color = cv2.applyColorMap(d_img, cv2.COLORMAP_JET)
    cv2.imwrite(str(out_path), d_color)


def process_one_camera(name, cfg):
    rgb_path = ROOT / cfg["rgb"]
    depth_path = ROOT / cfg["depth"]

    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Cannot read RGB image: {rgb_path}")

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Cannot read depth image: {depth_path}")

    if depth_raw.ndim == 3:
        raise ValueError(f"{name}: depth image has 3 channels, expected single-channel depth")

    depth_scale = float(cfg.get("depth_scale", 0.001))
    depth_m = depth_raw.astype(np.float32) * depth_scale

    aligned = bool(cfg.get("depth_aligned_to_color", True))
    if aligned:
        intr = cfg["color"]
        intr_name = "color"
    else:
        intr = cfg["depth_intrinsic"]
        intr_name = "depth_intrinsic"

    print("=" * 80)
    print(f"[{name}]")
    print(f"RGB path:   {rgb_path}")
    print(f"Depth path: {depth_path}")
    print(f"RGB shape:   {rgb.shape}, dtype={rgb.dtype}")
    print(f"Depth shape: {depth_raw.shape}, dtype={depth_raw.dtype}")
    print(f"Using intrinsic: {intr_name}")
    print(f"fx={intr['fx']}, fy={intr['fy']}, cx={intr['cx']}, cy={intr['cy']}")
    print(f"depth_scale={depth_scale}")

    valid = (depth_m > 0) & np.isfinite(depth_m)
    print(f"Valid depth pixels: {valid.sum()} / {depth_m.size}")

    if valid.any():
        vals = depth_m[valid]
        print(f"Depth meter min: {vals.min():.4f}")
        print(f"Depth meter max: {vals.max():.4f}")
        print(f"Depth meter mean: {vals.mean():.4f}")
        print(f"Depth meter p01: {np.percentile(vals, 1):.4f}")
        print(f"Depth meter p50: {np.percentile(vals, 50):.4f}")
        print(f"Depth meter p99: {np.percentile(vals, 99):.4f}")

    if rgb.shape[:2] != depth_raw.shape[:2]:
        print(f"[WARN] RGB and depth shape mismatch: rgb={rgb.shape[:2]}, depth={depth_raw.shape[:2]}")
        print("[WARN] If depth is aligned to color, their resolution should usually match.")

    points, colors = depth_to_points(depth_m, rgb, intr)

    print(f"Saved point count: {len(points)}")
    if len(points) == 0:
        print(f"[WARN] {name}: no valid points after filtering")
        return

    ply_path = ROOT / f"{name}_pointcloud.ply"
    preview_path = ROOT / f"{name}_depth_preview.png"

    write_ply(ply_path, points, colors)
    save_depth_preview(depth_m, preview_path)

    print(f"PLY saved to: {ply_path}")
    print(f"Depth preview saved to: {preview_path}")


def main():
    with open(ROOT / "cameras.json", "r") as f:
        cameras = json.load(f)

    for name, cfg in cameras.items():
        process_one_camera(name, cfg)


if __name__ == "__main__":
    main()
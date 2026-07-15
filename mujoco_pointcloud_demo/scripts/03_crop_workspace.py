from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# 初始工作空间范围，单位 meter
# 先按 Franka base 周围桌面区域裁剪，后面可以根据可视化再调
CROP = {
    "x_min": -0.30,
    "x_max": 1.30,
    "y_min": -1.20,
    "y_max": 1.20,
    "z_min": -0.10,
    "z_max": 0.90,
}


def read_ascii_ply(path):
    with open(path, "r") as f:
        lines = f.readlines()

    end_idx = None
    n_vertices = None

    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            n_vertices = int(line.strip().split()[-1])
        if line.strip() == "end_header":
            end_idx = i
            break

    if end_idx is None:
        raise ValueError(f"No end_header found in {path}")

    data_lines = lines[end_idx + 1:end_idx + 1 + n_vertices]
    arr = np.loadtxt(data_lines, dtype=np.float64)

    points = arr[:, :3]
    colors = arr[:, 3:6].astype(np.uint8)

    return points, colors


def write_ply(path, points, colors):
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)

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


def summarize(name, points):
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


def crop_points(points, colors):
    m = (
        (points[:, 0] >= CROP["x_min"]) & (points[:, 0] <= CROP["x_max"]) &
        (points[:, 1] >= CROP["y_min"]) & (points[:, 1] <= CROP["y_max"]) &
        (points[:, 2] >= CROP["z_min"]) & (points[:, 2] <= CROP["z_max"])
    )
    return points[m], colors[m], m


def process_one(filename):
    path = OUT / filename
    points, colors = read_ascii_ply(path)

    summarize(filename + " before crop", points)

    cropped_points, cropped_colors, mask = crop_points(points, colors)

    print("  crop keep ratio:", float(mask.mean()))
    summarize(filename + " after crop", cropped_points)

    out_path = OUT / filename.replace(".ply", "_cropped.ply")
    write_ply(out_path, cropped_points, cropped_colors)
    print("  saved:", out_path)


def main():
    print("Workspace crop range:")
    for k, v in CROP.items():
        print(f"  {k}: {v}")

    for filename in [
        "cam_left_base_pointcloud.ply",
        "cam_right_base_pointcloud.ply",
        "fused_base_pointcloud.ply",
    ]:
        process_one(filename)

    print("\n[DONE] Cropped workspace pointcloud saved.")


if __name__ == "__main__":
    main()

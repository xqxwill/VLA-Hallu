from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo")
OUT = ROOT / "outputs"

IN_NPZ = OUT / "custom_mujoco_demo_with_robot.npz"
OUT_NPZ = OUT / "custom_mujoco_demo_with_robot_clean_scene.npz"
OUT_PLY = OUT / "clean_scene_without_robot_check.ply"

REMOVE_DIST = 0.03  # 3cm


def write_ply(path, points, colors):
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors)

    if colors.dtype != np.uint8:
        if colors.max() <= 1.5:
            colors = colors * 255.0
        colors = colors.clip(0, 255).astype(np.uint8)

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
            f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def main():
    data = np.load(IN_NPZ, allow_pickle=True)

    scene_points = data["scene_points"].astype(np.float32)
    scene_colors = data["scene_colors"]
    robot_points_traj = data["robot_points_traj"].astype(np.float32)

    robot0 = robot_points_traj[0].astype(np.float32)

    tree = cKDTree(robot0)
    d, _ = tree.query(scene_points, k=1)

    keep = d >= REMOVE_DIST
    remove = ~keep

    clean_points = scene_points[keep]
    clean_colors = scene_colors[keep]

    print("IN_NPZ :", IN_NPZ)
    print("OUT_NPZ:", OUT_NPZ)
    print("REMOVE_DIST:", REMOVE_DIST)

    print("\n[before]")
    print("  scene_points:", scene_points.shape)
    print("  min xyz:", scene_points.min(axis=0).tolist())
    print("  max xyz:", scene_points.max(axis=0).tolist())

    print("\n[remove]")
    print("  removed:", int(remove.sum()), "/", len(scene_points), "ratio:", float(remove.mean()))
    print("  kept:", int(keep.sum()), "/", len(scene_points), "ratio:", float(keep.mean()))
    print("  distance removed p01/p50/p99:", np.percentile(d[remove], [1, 50, 99]).tolist() if remove.any() else None)

    print("\n[after]")
    print("  clean_points:", clean_points.shape)
    print("  min xyz:", clean_points.min(axis=0).tolist())
    print("  max xyz:", clean_points.max(axis=0).tolist())
    print("  z p01/p50/p99:", np.percentile(clean_points[:, 2], [1, 50, 99]).tolist())

    # 保存原 npz 中所有字段，只替换 scene_points / scene_colors
    save_dict = {}
    for k in data.files:
        save_dict[k] = data[k]

    save_dict["scene_points"] = clean_points.astype(np.float32)
    save_dict["scene_colors"] = clean_colors
    save_dict["clean_scene_remove_dist"] = np.array(REMOVE_DIST, dtype=np.float32)
    save_dict["clean_scene_removed_count"] = np.array(remove.sum(), dtype=np.int32)
    save_dict["clean_scene_kept_count"] = np.array(keep.sum(), dtype=np.int32)

    np.savez_compressed(OUT_NPZ, **save_dict)
    write_ply(OUT_PLY, clean_points, clean_colors)

    print("\nSaved:")
    print(" ", OUT_NPZ)
    print(" ", OUT_PLY)


if __name__ == "__main__":
    main()

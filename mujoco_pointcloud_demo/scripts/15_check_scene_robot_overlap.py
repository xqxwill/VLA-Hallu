from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo")
NPZ = ROOT / "outputs/custom_mujoco_demo_with_robot.npz"

data = np.load(NPZ, allow_pickle=True)
scene = data["scene_points"].astype(np.float32)
robot0 = data["robot_points_traj"][0].astype(np.float32)

tree = cKDTree(robot0)
d, idx = tree.query(scene, k=1)

print("scene:", scene.shape)
print("robot0:", robot0.shape)
print("distance scene -> robot0")
print("min/max/mean:", float(d.min()), float(d.max()), float(d.mean()))
print("p01/p05/p10/p50/p90/p95/p99:", np.percentile(d, [1,5,10,50,90,95,99]))

for th in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]:
    print(f"scene points within {th:.2f}m of robot0:", int((d < th).sum()), "/", len(d), "ratio", float((d < th).mean()))

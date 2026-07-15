from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo")
PRED = ROOT / "outputs/custom_mujoco_pointworld_prediction.npz"

data = np.load(PRED, allow_pickle=True)
scene = data["scene_points"].astype(np.float32)
robot = data["robot_points_traj"].astype(np.float32)
pred = data["pred_scene_points_traj"].astype(np.float32)

tree = cKDTree(scene)

print("scene:", scene.shape)
print("robot:", robot.shape)

for t in range(robot.shape[0]):
    d, idx = tree.query(robot[t], k=1)
    print(
        f"frame {t:02d}: "
        f"min={d.min():.4f} m, "
        f"p01={np.percentile(d,1):.4f}, "
        f"p05={np.percentile(d,5):.4f}, "
        f"p50={np.percentile(d,50):.4f}, "
        f"num<2cm={(d < 0.02).sum()}, "
        f"num<5cm={(d < 0.05).sum()}"
    )

disp = np.linalg.norm(pred[-1] - pred[0], axis=1)
print()
print("pred scene displacement:")
print("min/max/mean:", disp.min(), disp.max(), disp.mean())
print("p50/p95/p99:", np.percentile(disp, [50,95,99]))

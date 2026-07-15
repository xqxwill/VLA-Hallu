import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

camera_json = DATA / "camera.json"
if not camera_json.exists():
    camera_json = DATA / "cameras.json"

print("ROOT:", ROOT)
print("DATA:", DATA)
print("camera_json:", camera_json)

required = [
    DATA / "cam_left_rgb.png",
    DATA / "cam_left_depth.npy",
    DATA / "cam_right_rgb.png",
    DATA / "cam_right_depth.npy",
    camera_json,
]

print("\n[1] Check file existence")
for p in required:
    print(f"{p.name:24s}", "OK" if p.exists() else "MISSING")

if not all(p.exists() for p in required):
    raise FileNotFoundError("Some required files are missing.")


def check_rgb(path):
    img = np.array(Image.open(path))
    print(f"\n[RGB] {path.name}")
    print("  shape:", img.shape)
    print("  dtype:", img.dtype)
    print("  min/max:", img.min(), img.max())

    if img.ndim != 3 or img.shape[2] not in [3, 4]:
        print("  [WARN] RGB image is not HxWx3 or HxWx4.")
    if img.shape[0] != 480 or img.shape[1] != 640:
        print("  [WARN] RGB image size is not 480x640.")


def check_depth(path):
    depth = np.load(path)
    print(f"\n[DEPTH] {path.name}")
    print("  shape:", depth.shape)
    print("  dtype:", depth.dtype)
    print("  finite ratio:", np.isfinite(depth).mean())

    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() == 0:
        print("  [ERROR] No valid positive depth.")
        return

    d = depth[valid]
    print("  min/max:", float(d.min()), float(d.max()))
    print("  p01/p50/p99:", np.percentile(d, [1, 50, 99]).tolist())

    med = float(np.median(d))
    if med > 20:
        print("  [WARN] depth median > 20. This looks like millimeter, not meter.")
    elif med < 0.05:
        print("  [WARN] depth median < 0.05 m. Depth may be too small or wrongly scaled.")
    else:
        print("  [OK] depth range looks like meter scale.")


check_rgb(DATA / "cam_left_rgb.png")
check_depth(DATA / "cam_left_depth.npy")
check_rgb(DATA / "cam_right_rgb.png")
check_depth(DATA / "cam_right_depth.npy")


print("\n[2] Check camera json")
with open(camera_json, "r") as f:
    cam_data = json.load(f)

print("top-level keys:", list(cam_data.keys()))

if "image_size" in cam_data:
    print("image_size:", cam_data["image_size"])

if "coordinate_conventions" in cam_data:
    print("coordinate_conventions:")
    for k, v in cam_data["coordinate_conventions"].items():
        print(f"  {k}: {v}")

cams = cam_data.get("cameras", {})
print("camera names:", list(cams.keys()))

for name, cam in cams.items():
    print(f"\n[CAMERA] {name}")

    intr = cam.get("intrinsic", {})
    print("  fx fy cx cy:",
          intr.get("fx"), intr.get("fy"), intr.get("cx"), intr.get("cy"))

    ext = cam.get("extrinsic", {})
    for key in ["T_world_cam", "T_cam_world", "T_base_cam", "T_cam_base"]:
        if key not in ext:
            print(f"  [WARN] missing extrinsic/{key}")
            continue

        T = np.array(ext[key], dtype=np.float64)
        print(f"  {key}: shape {T.shape}")

        if T.shape != (4, 4):
            print(f"    [ERROR] {key} is not 4x4")
            continue

        R = T[:3, :3]
        t = T[:3, 3]
        orth_err = np.linalg.norm(R.T @ R - np.eye(3))
        det = np.linalg.det(R)
        print(f"    t = {t.tolist()}")
        print(f"    R_orth_err = {orth_err:.3e}, det = {det:.6f}")

        if orth_err > 1e-5:
            print("    [WARN] Rotation is not very orthogonal.")
        if abs(det - 1.0) > 1e-5:
            print("    [WARN] det(R) is not close to 1.")

    if "checks" in cam:
        print("  checks exist: yes")
    else:
        print("  checks exist: no")

print("\n[DONE] Input check finished.")

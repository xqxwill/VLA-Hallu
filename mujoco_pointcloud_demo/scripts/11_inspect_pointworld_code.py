from pathlib import Path
import re

ROOT = Path("/wuqingyaoa800/XQX/P/PointWorld")
OUT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo/outputs/pointworld_code_inspect.txt")

patterns = [
    "def main",
    "argparse",
    "model_path",
    "load_state_dict",
    "torch.load",
    "DataLoader",
    "dataset",
    "batch",
    "model(",
    "forward",
    "scene_points",
    "scene_flows",
    "scene_colors",
    "robot_points",
    "robot_points_traj",
    "robot",
    "pred",
    "prediction",
    "flow",
    "viser",
]

py_files = sorted(ROOT.rglob("*.py"))

with open(OUT, "w") as out:
    out.write(f"ROOT: {ROOT}\n")
    out.write(f"num py files: {len(py_files)}\n\n")

    out.write("========== Python files ==========\n")
    for p in py_files:
        rel = p.relative_to(ROOT)
        # 跳过太深/明显无关的第三方大文件
        s = str(rel)
        if "__pycache__" in s:
            continue
        out.write(str(rel) + "\n")

    out.write("\n\n========== eval.py head ==========\n")
    eval_py = ROOT / "eval.py"
    if eval_py.exists():
        lines = eval_py.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines[:260], start=1):
            out.write(f"{i:04d}: {line}\n")
    else:
        out.write("eval.py not found\n")

    out.write("\n\n========== Grep important patterns ==========\n")
    for p in py_files:
        rel = p.relative_to(ROOT)
        s = str(rel)
        if "__pycache__" in s:
            continue
        try:
            lines = p.read_text(errors="ignore").splitlines()
        except Exception:
            continue

        hits = []
        for i, line in enumerate(lines, start=1):
            low = line.lower()
            if any(pattern.lower() in low for pattern in patterns):
                hits.append((i, line))

        if hits:
            out.write(f"\n----- {rel} -----\n")
            for i, line in hits[:80]:
                out.write(f"{i:04d}: {line}\n")

print("saved:", OUT)

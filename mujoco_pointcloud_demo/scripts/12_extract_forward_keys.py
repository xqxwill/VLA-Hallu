from pathlib import Path
import re

ROOT = Path("/wuqingyaoa800/XQX/P/PointWorld")
OUT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo/outputs/forward_keys_inspect.txt")

TARGET_FILES = [
    "pointworld/base.py",
    "training/trainer.py",
    "dataset_components/collate.py",
    "dataset_components/dataloader.py",
    "dataset_components/transforms.py",
    "dataset_components/decoders.py",
    "dataset_components/pipeline.py",
    "dataset_components/robot.py",
    "pointworld/losses.py",
    "pointworld/metrics.py",
    "visualization/prediction_viz/sample.py",
    "visualization/prediction_viz/visualizer.py",
    "visualization/viser_flow/scene_builder.py",
]

KEY_PATTERNS = [
    r'batch\["([^"]+)"\]',
    r"batch\['([^']+)'\]",
    r'outputs\["([^"]+)"\]',
    r"outputs\['([^']+)'\]",
]

IMPORTANT_WORDS = [
    "def forward",
    "def loss",
    "def loss_fn",
    "return",
    "scene",
    "robot",
    "exists",
    "context",
    "supervised",
    "flow",
    "points",
    "colors",
    "features",
    "offset",
    "batch",
    "outputs",
    "prediction",
    "pred",
]

def print_context(lines, idx, radius=8):
    start = max(0, idx - radius)
    end = min(len(lines), idx + radius + 1)
    return start, end

with open(OUT, "w") as out:
    out.write("========== Extract PointWorld forward/batch keys ==========\n\n")

    all_batch_keys = set()
    all_output_keys = set()

    for rel in TARGET_FILES:
        path = ROOT / rel
        out.write(f"\n\n==================== {rel} ====================\n")
        if not path.exists():
            out.write("MISSING\n")
            continue

        text = path.read_text(errors="ignore")
        lines = text.splitlines()

        # 1) collect keys
        for pat in KEY_PATTERNS:
            for m in re.finditer(pat, text):
                key = m.group(1)
                if "batch" in pat:
                    all_batch_keys.add(key)
                else:
                    all_output_keys.add(key)

        # 2) print def forward contexts
        for i, line in enumerate(lines):
            low = line.lower()
            if "def forward" in low or "def loss_fn" in low or "def loss" in low:
                s, e = print_context(lines, i, radius=35)
                out.write(f"\n----- context around line {i+1}: {line.strip()} -----\n")
                for j in range(s, e):
                    out.write(f"{j+1:04d}: {lines[j]}\n")

        # 3) print important key usage lines
        out.write("\n----- important lines -----\n")
        hit_count = 0
        for i, line in enumerate(lines):
            low = line.lower()
            if any(w in low for w in IMPORTANT_WORDS):
                out.write(f"{i+1:04d}: {line}\n")
                hit_count += 1
                if hit_count >= 220:
                    out.write("... truncated ...\n")
                    break

    out.write("\n\n========== Unique batch keys ==========\n")
    for k in sorted(all_batch_keys):
        out.write(k + "\n")

    out.write("\n\n========== Unique output keys ==========\n")
    for k in sorted(all_output_keys):
        out.write(k + "\n")

print("saved:", OUT)

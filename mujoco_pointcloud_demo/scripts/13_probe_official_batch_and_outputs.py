import sys
from pathlib import Path

POINTWORLD_ROOT = Path("/wuqingyaoa800/XQX/P/PointWorld")
if str(POINTWORLD_ROOT) not in sys.path:
    sys.path.insert(0, str(POINTWORLD_ROOT))

import torch

# 让 parse_args 读到和你之前 smoke eval 类似的参数
sys.argv = [
    "probe_official_batch_and_outputs.py",
    "--model_path", "pretrained_checkpoints/small-droid/model-best.pt",
    "--domains", "droid",
    "--data_dirs", "/wuqingyaoa800/XQX/P/pointworld_droid_subset_restored/droid/wds",
    "--allow_missing_confidence_mask=true",
    "--batch_size", "1",
    "--eval_num_batches", "1",
    "--eval_viz_num", "0",
]

from arguments import parse_args
from evaluation.tester import Tester
from dataset_components.constants import RELEASE_EVAL_SPLITS


def describe_value(name, v):
    if isinstance(v, torch.Tensor):
        print(
            f"{name:35s} Tensor "
            f"shape={tuple(v.shape)} dtype={v.dtype} "
            f"device={v.device} finite={bool(torch.isfinite(v).all()) if v.is_floating_point() else 'NA'}"
        )
        if v.numel() > 0 and v.is_floating_point():
            print(
                f"{'':35s} min={float(v.min()):.6g} "
                f"max={float(v.max()):.6g} "
                f"mean={float(v.mean()):.6g}"
            )
    elif isinstance(v, (list, tuple)):
        print(f"{name:35s} {type(v).__name__} len={len(v)} sample={v[:3]}")
    else:
        print(f"{name:35s} {type(v).__name__}: {v}")


def main():
    args = parse_args()
    tester = Tester(args)
    tester.model.eval()

    print("\n[Release eval splits]")
    print(RELEASE_EVAL_SPLITS)

    split = RELEASE_EVAL_SPLITS[0]
    print("\nUsing split:", split)

    dl, info = tester._build_eval_loader(split)
    print("\n[Dataloader info type]")
    print(type(info), info if isinstance(info, (str, int, float, dict, list, tuple)) else "")

    batch = next(iter(dl))

    print("\n================ BATCH KEYS ================")
    for k in sorted(batch.keys()):
        describe_value(k, batch[k])

    # 移到 device
    device = tester.device
    batch_dev = {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

    print("\n================ MODEL OUTPUTS ================")
    with torch.no_grad():
        outputs = tester.model(batch_dev, training=False)

    if isinstance(outputs, dict):
        for k in sorted(outputs.keys()):
            describe_value(k, outputs[k])
    else:
        print("outputs type:", type(outputs))
        print(outputs)

    print("\n================ SELECTED VALUES ================")
    for k in [
        "__domain__",
        "scene_flows",
        "scene_features",
        "scene_exists",
        "scene_context_mask",
        "scene_supervised_mask",
        "robot_flows",
        "robot_features",
        "robot_exists",
    ]:
        if k in batch:
            describe_value(k, batch[k])
        else:
            print(k, "MISSING")

    print("\n[DONE]")


if __name__ == "__main__":
    main()

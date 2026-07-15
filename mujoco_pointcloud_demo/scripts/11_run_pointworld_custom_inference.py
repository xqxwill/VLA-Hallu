import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


POINTWORLD_ROOT = Path("/wuqingyaoa800/XQX/P/PointWorld")
if str(POINTWORLD_ROOT) not in sys.path:
    sys.path.insert(0, str(POINTWORLD_ROOT))

ROOT = Path("/wuqingyaoa800/XQX/P/mujoco_pointcloud_demo")
OUT = ROOT / "outputs"

# Prefer clean scene without initial robot residual points.
CLEAN_INPUT_NPZ = OUT / "custom_mujoco_demo_with_robot_clean_scene.npz"
RAW_INPUT_NPZ = OUT / "custom_mujoco_demo_with_robot.npz"
INPUT_NPZ = CLEAN_INPUT_NPZ if CLEAN_INPUT_NPZ.exists() else RAW_INPUT_NPZ
OUTPUT_NPZ = OUT / "custom_mujoco_pointworld_prediction.npz"

MODEL_PATH = POINTWORLD_ROOT / "pretrained_checkpoints/small-droid/model-best.pt"
DATA_DIR = Path("/wuqingyaoa800/XQX/P/pointworld_droid_subset_restored/droid/wds")

# 官方 DROID batch 里 robot_flows 是 (1, 11, 176, 3)
ROBOT_POINTS_FOR_MODEL = 176
PRED_HORIZON = 11

RNG = np.random.default_rng(2026)


def make_scene_features(scene_points, scene_colors):
    """
    构造 PointWorld 需要的 scene_features: (1, 1, Ns, 31)

    注意：这里是 custom demo 的近似特征，不是官方完整 DINO/normal 特征。
    目的：先跑通官方模型推理链路。
    """
    Ns = scene_points.shape[0]
    feat = np.zeros((1, 1, Ns, 31), dtype=np.float32)

    colors = scene_colors.astype(np.float32)
    if colors.max() > 1.5:
        colors = colors / 255.0

    colors_11 = colors * 2.0 - 1.0

    # 简单填入颜色、坐标和常数项
    feat[0, 0, :, 0:3] = colors_11
    feat[0, 0, :, 3:6] = scene_points.astype(np.float32)
    feat[0, 0, :, 6] = 1.0

    return feat



def load_camera_batch_fields():
    """
    Add official-style camera fields expected by PointWorld scene_featurizer.

    Optimized version:
      1. cam_left  -> cam0, cam_right -> cam1
      2. resize RGB-D from 640x480 to 320x180, closer to official DROID batch
      3. scale intrinsics after resize
      4. remove MuJoCo far-plane depth by setting depth outside [0.05, 5.0] to 0
      5. cam*_extrinsic uses T_cam_base: base/world points -> OpenCV camera frame
    """
    import json

    data_dir = ROOT / "data"
    camera_json = data_dir / "camera.json"
    if not camera_json.exists():
        camera_json = data_dir / "cameras.json"

    with open(camera_json, "r") as f:
        camera_data = json.load(f)

    target_w, target_h = 320, 180
    z_min, z_max = 0.05, 5.0

    mapping = [
        ("cam0", "cam_left"),
        ("cam1", "cam_right"),
    ]

    fields = {}

    for official_name, src_name in mapping:
        rgb_path = data_dir / f"{src_name}_rgb.png"
        depth_path = data_dir / f"{src_name}_depth.npy"

        if not rgb_path.exists():
            raise FileNotFoundError(rgb_path)
        if not depth_path.exists():
            raise FileNotFoundError(depth_path)

        rgb_full = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        depth_full = np.load(depth_path).astype(np.float32)

        h0, w0 = depth_full.shape
        assert rgb_full.shape[:2] == (h0, w0), f"{src_name}: RGB/depth size mismatch"

        # Filter MuJoCo far plane / invalid depth before resizing.
        depth_full = depth_full.copy()
        valid = np.isfinite(depth_full) & (depth_full > z_min) & (depth_full < z_max)
        depth_full[~valid] = 0.0

        # Resize RGB with bilinear; depth with nearest to avoid creating fake surfaces.
        rgb = np.array(
            Image.fromarray(rgb_full).resize((target_w, target_h), resample=Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

        depth = np.array(
            Image.fromarray(depth_full).resize((target_w, target_h), resample=Image.Resampling.NEAREST),
            dtype=np.float32,
        )

        cam = camera_data["cameras"][src_name]
        K = np.array(cam["intrinsic"]["K"], dtype=np.float32)

        sx = target_w / float(w0)
        sy = target_h / float(h0)

        K_resized = K.copy()
        K_resized[0, 0] *= sx
        K_resized[0, 2] *= sx
        K_resized[1, 1] *= sy
        K_resized[1, 2] *= sy

        # For projection in camera featurizer, use base -> camera.
        T_cam_base = np.array(cam["extrinsic"]["T_cam_base"], dtype=np.float32)

        fields[f"{official_name}_exists"] = np.array([True], dtype=np.bool_)
        fields[f"{official_name}_initial_rgb"] = rgb[None, ...]
        fields[f"{official_name}_initial_depth"] = depth[None, ...]
        fields[f"{official_name}_intrinsic"] = K_resized[None, ...]
        fields[f"{official_name}_extrinsic"] = T_cam_base[None, ...]

        depth_valid = depth[depth > 0]
        print(f"[camera fields optimized] {official_name} <- {src_name}")
        print("  original rgb/depth:", rgb_full.shape, depth_full.shape)
        print("  resized rgb/depth:", rgb.shape, depth.shape)
        print("  valid depth ratio after filtering:", float((depth > 0).mean()))
        if depth_valid.size > 0:
            print("  depth valid min/max/median:", float(depth_valid.min()), float(depth_valid.max()), float(np.median(depth_valid)))
        print("  K resized fx fy cx cy:", float(K_resized[0,0]), float(K_resized[1,1]), float(K_resized[0,2]), float(K_resized[1,2]))
        print("  extrinsic = T_cam_base")

    return fields



def make_robot_features(robot_points_traj, gripper_positions=None):
    """
    构造更接近官方 gather_features() 的 robot_features: (1, T, Nr, 16)

    官方默认 robot_features 顺序：
      robot_flows        : 3
      robot_colors       : 3, magenta = [1, 0, 1]
      robot_normals      : 3
      gripper_open       : 1
      robot_velocity     : 3
      robot_acceleration : 3

    合计 16 维。

    说明：
      当前 robot_normals 是近似值，因为 09 脚本暂时只保存了 robot_points_traj，
      没有保存 MuJoCo mesh surface normals。这里用点相对机器人中心的单位方向近似。
    """
    T, Nr, _ = robot_points_traj.shape
    p = robot_points_traj.astype(np.float32)

    # 1) robot_flows: absolute robot point trajectory, (T, Nr, 3)
    robot_flows = p

    # 2) robot_colors: official uses magenta for robot colors, (T, Nr, 3)
    robot_colors = np.ones((T, Nr, 3), dtype=np.float32)
    robot_colors[:, :, 0] = 1.0
    robot_colors[:, :, 1] = 0.0
    robot_colors[:, :, 2] = 1.0

    # 3) robot_normals: approximate unit vectors from robot center to point
    center = p.mean(axis=1, keepdims=True)  # (T, 1, 3)
    robot_normals = p - center
    norm = np.linalg.norm(robot_normals, axis=-1, keepdims=True)
    robot_normals = robot_normals / np.maximum(norm, 1e-6)
    robot_normals = robot_normals.astype(np.float32)

    # 4) gripper_open: (T, Nr, 1)
    if gripper_positions is not None and len(gripper_positions) == T:
        g = np.asarray(gripper_positions, dtype=np.float32).reshape(T)
        # Panda finger range: 0~0.04
        g_norm = np.clip(g / 0.04, 0.0, 1.0).astype(np.float32)
    else:
        g_norm = np.zeros((T,), dtype=np.float32)

    gripper_open = g_norm[:, None, None].repeat(Nr, axis=1)  # (T, Nr, 1)

    # 5) robot_velocity / robot_acceleration
    # 尽量使用官方 compute_flow_derivatives；失败时用简单差分兜底。
    try:
        from dataset_components.transforms import compute_flow_derivatives
        robot_velocity, robot_acceleration = compute_flow_derivatives(robot_flows)
        robot_velocity = robot_velocity.astype(np.float32)
        robot_acceleration = robot_acceleration.astype(np.float32)
    except Exception as exc:
        print("[WARN] failed to use official compute_flow_derivatives:", repr(exc))
        robot_velocity = np.zeros_like(robot_flows, dtype=np.float32)
        robot_velocity[1:] = robot_flows[1:] - robot_flows[:-1]
        robot_acceleration = np.zeros_like(robot_flows, dtype=np.float32)
        robot_acceleration[1:] = robot_velocity[1:] - robot_velocity[:-1]

    feat = np.concatenate(
        [
            robot_flows,
            robot_colors,
            robot_normals,
            gripper_open,
            robot_velocity,
            robot_acceleration,
        ],
        axis=-1,
    ).astype(np.float32)

    assert feat.shape == (T, Nr, 16), f"robot_features shape wrong: {feat.shape}"

    print("\n[robot_features official-like]")
    print("  robot_flows        :", robot_flows.shape, float(robot_flows.min()), float(robot_flows.max()))
    print("  robot_colors       :", robot_colors.shape, "unique first:", robot_colors[0, 0].tolist())
    print("  robot_normals      :", robot_normals.shape, float(robot_normals.min()), float(robot_normals.max()))
    print("  gripper_open       :", gripper_open.shape, "min/max:", float(gripper_open.min()), float(gripper_open.max()))
    print("  robot_velocity     :", robot_velocity.shape, float(robot_velocity.min()), float(robot_velocity.max()))
    print("  robot_acceleration :", robot_acceleration.shape, float(robot_acceleration.min()), float(robot_acceleration.max()))
    print("  final feat         :", feat.shape, float(feat.min()), float(feat.max()), float(feat.mean()))

    return feat[None, ...]


def to_tensor_batch(batch_np, device):
    batch = {}
    for k, v in batch_np.items():
        if isinstance(v, np.ndarray):
            if v.dtype == np.bool_:
                batch[k] = torch.from_numpy(v).to(device)
            elif np.issubdtype(v.dtype, np.integer):
                batch[k] = torch.from_numpy(v).to(device)
            else:
                batch[k] = torch.from_numpy(v.astype(np.float32)).to(device)
        else:
            batch[k] = v
    return batch


def summarize_points(name, arr):
    print(f"\n[{name}]")
    print("  shape:", arr.shape)
    print("  dtype:", arr.dtype)
    print("  min xyz:", arr.min(axis=0).tolist())
    print("  max xyz:", arr.max(axis=0).tolist())
    print("  mean xyz:", arr.mean(axis=0).tolist())
    print("  z p01/p50/p99:", np.percentile(arr[:, 2], [1, 50, 99]).tolist())


def main():
    if not INPUT_NPZ.exists():
        raise FileNotFoundError(INPUT_NPZ)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    print("INPUT_NPZ:", INPUT_NPZ)
    print("MODEL_PATH:", MODEL_PATH)
    print("DATA_DIR:", DATA_DIR)

    demo = np.load(INPUT_NPZ, allow_pickle=True)

    scene_points = demo["scene_points"].astype(np.float32)
    scene_colors = demo["scene_colors"].astype(np.float32)
    robot_points_traj_full = demo["robot_points_traj"].astype(np.float32)
    gripper_positions = demo["gripper_positions"].astype(np.float32)

    Ns = scene_points.shape[0]
    T, Nr_full, _ = robot_points_traj_full.shape

    if T != PRED_HORIZON:
        raise ValueError(f"Expected T=11, got {T}")

    # 下采样 robot points 到官方 DROID batch 的 176 个点
    if Nr_full >= ROBOT_POINTS_FOR_MODEL:
        robot_idx = RNG.choice(Nr_full, ROBOT_POINTS_FOR_MODEL, replace=False)
    else:
        robot_idx = RNG.choice(Nr_full, ROBOT_POINTS_FOR_MODEL, replace=True)

    robot_points_traj = robot_points_traj_full[:, robot_idx, :].astype(np.float32)
    Nr = robot_points_traj.shape[1]

    summarize_points("scene_points", scene_points)
    summarize_points("robot frame0 used by model", robot_points_traj[0])
    summarize_points("robot frame10 used by model", robot_points_traj[-1])

    # scene_flows 推理时只需要第 0 帧真实场景坐标。
    # 未来帧这里重复第 0 帧，占位即可；forward 主要取 scene_flows[:, 0]。
    scene_flows = np.repeat(scene_points[None, None, :, :], PRED_HORIZON, axis=1).astype(np.float32)

    scene_features = make_scene_features(scene_points, scene_colors)
    robot_features = make_robot_features(robot_points_traj, gripper_positions)

    scene_exists = np.ones((1, PRED_HORIZON, Ns), dtype=np.bool_)
    robot_exists = np.ones((1, PRED_HORIZON, Nr), dtype=np.bool_)

    # 这些 mask 不是 forward 必需，但保存/后续兼容有用。
    scene_context_mask = np.zeros((1, PRED_HORIZON, Ns, 1), dtype=np.float32)
    scene_context_mask[:, 0, :, 0] = 1.0

    scene_supervised_mask = np.ones((1, PRED_HORIZON, Ns), dtype=np.bool_)
    scene_supervised_mask[:, 0, :] = False

    batch_np = {
        "__domain__": ["droid"],
        "scene_flows": scene_flows,
        "scene_features": scene_features,
        "scene_exists": scene_exists,
        "scene_context_mask": scene_context_mask,
        "scene_supervised_mask": scene_supervised_mask,
        "robot_flows": robot_points_traj[None, ...].astype(np.float32),
        "robot_features": robot_features.astype(np.float32),
        "robot_exists": robot_exists,
    }

    # Add RGB-D camera fields so official PointWorld scene_featurizer can run.
    camera_fields = load_camera_batch_fields()
    batch_np.update(camera_fields)

    print("\n[Custom batch]")
    for k, v in batch_np.items():
        if isinstance(v, np.ndarray):
            print(f"  {k:24s} shape={v.shape} dtype={v.dtype}")
        else:
            print(f"  {k:24s} {v}")

    # 伪造 argv，让官方 Tester 正常加载 checkpoint 和模型 contract
    sys.argv = [
        "custom_inference",
        "--model_path", str(MODEL_PATH),
        "--domains", "droid",
        "--data_dirs", str(DATA_DIR),
        "--allow_missing_confidence_mask=true",
        "--batch_size", "1",
        "--eval_num_batches", "1",
        "--eval_viz_num", "0",
    ]

    from arguments import parse_args
    from evaluation.tester import Tester

    args = parse_args()
    tester = Tester(args)
    tester.model.eval()

    device = tester.device
    print("\nUsing device:", device)

    batch = to_tensor_batch(batch_np, device)

    # Use official PointWorld RGB-D scene featurizer.
    # Camera fields cam0/cam1 are provided in the custom batch.
    with torch.no_grad():
        outputs = tester.model(batch, training=False)

    print("\n[Model outputs]")
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:24s} shape={tuple(v.shape)} dtype={v.dtype}")
        else:
            print(f"  {k:24s} {type(v)} {v}")

    pred_scene_points_traj = outputs["scene_flows"][0].detach().cpu().float().numpy()
    pred_norm = outputs["pred"][0].detach().cpu().float().numpy()
    confidence = outputs.get("confidence", None)
    if isinstance(confidence, torch.Tensor):
        confidence_np = confidence[0].detach().cpu().float().numpy()
    else:
        confidence_np = np.ones((PRED_HORIZON, Ns), dtype=np.float32)

    summarize_points("pred scene frame0", pred_scene_points_traj[0])
    summarize_points("pred scene frame10", pred_scene_points_traj[-1])

    scene_disp = np.linalg.norm(pred_scene_points_traj[-1] - pred_scene_points_traj[0], axis=1)
    print("\n[predicted scene displacement frame10-frame0]")
    print("  min/max/mean:", float(scene_disp.min()), float(scene_disp.max()), float(scene_disp.mean()))
    print("  p01/p50/p95/p99:", np.percentile(scene_disp, [1, 50, 95, 99]).tolist())

    np.savez_compressed(
        OUTPUT_NPZ,
        scene_points=scene_points,
        scene_colors=scene_colors,
        robot_points_traj=robot_points_traj,
        robot_idx=robot_idx,
        pred_scene_points_traj=pred_scene_points_traj.astype(np.float32),
        pred_norm=pred_norm.astype(np.float32),
        confidence=confidence_np.astype(np.float32),
        custom_batch_scene_features=scene_features.astype(np.float32),
        custom_batch_robot_features=robot_features.astype(np.float32),
        note=np.array("Custom MuJoCo inference with approximate scene/robot features."),
    )

    print("\nSaved:")
    print(" ", OUTPUT_NPZ)
    print("\n[DONE] PointWorld custom inference finished.")


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

ACTION_JSON = DATA / "action.json"

if not ACTION_JSON.exists():
    raise FileNotFoundError(f"Missing {ACTION_JSON}")

with open(ACTION_JSON, "r") as f:
    action = json.load(f)

print("action_json:", ACTION_JSON)
print("top-level keys:", list(action.keys()))

action_type = action.get("action_type")
robot = action.get("robot")
unit = action.get("unit")
num_steps = action.get("num_steps")
joint_names = action.get("joint_names", [])
joint_positions = np.array(action.get("joint_positions", []), dtype=np.float64)
gripper_positions = np.array(action.get("gripper_positions", []), dtype=np.float64)

print("\n[Basic]")
print("  action_type:", action_type)
print("  robot:", robot)
print("  unit:", unit)
print("  num_steps:", num_steps)
print("  joint_names:", joint_names)

print("\n[Joint trajectory]")
print("  joint_positions shape:", joint_positions.shape)

if joint_positions.shape != (11, 7):
    print("  [ERROR] joint_positions should be shape (11, 7)")
else:
    print("  [OK] joint_positions shape is (11, 7)")

print("  min per joint:", joint_positions.min(axis=0).tolist())
print("  max per joint:", joint_positions.max(axis=0).tolist())
print("  first q:", joint_positions[0].tolist())
print("  last q:", joint_positions[-1].tolist())
print("  delta q last-first:", (joint_positions[-1] - joint_positions[0]).tolist())

step_delta = np.linalg.norm(np.diff(joint_positions, axis=0), axis=1)
print("  per-step joint delta norm:", step_delta.tolist())
print("  max per-step delta norm:", float(step_delta.max()) if len(step_delta) else None)

if unit == "degree":
    print("  [WARN] unit is degree. Later we need to convert to rad.")
elif unit == "rad":
    print("  [OK] unit is rad.")
else:
    print("  [WARN] unit should be rad or degree.")

# 简单检查 Franka 常见范围，不做强约束
if unit == "rad":
    if np.max(np.abs(joint_positions)) > 7.0:
        print("  [WARN] abs joint angle > 7 rad. Maybe unit is actually degree?")
    else:
        print("  [OK] joint magnitude looks like radians.")

print("\n[Gripper]")
print("  gripper_positions shape:", gripper_positions.shape)
if gripper_positions.shape == (11,):
    print("  [OK] gripper_positions shape is (11,)")
    print("  min/max:", float(gripper_positions.min()), float(gripper_positions.max()))
elif gripper_positions.size == 0:
    print("  [WARN] no gripper_positions found. We can fill default later.")
else:
    print("  [WARN] gripper_positions should be shape (11,)")

print("\n[DONE] Action check finished.")

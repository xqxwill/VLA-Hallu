import json
from pathlib import Path

import numpy as np
import mujoco


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

XML_PATH = Path((DATA / "mujoco_xml_path.txt").read_text().strip())
ACTION_JSON = DATA / "action.json"

INPUT_NPZ = OUT / "custom_mujoco_demo.npz"
OUTPUT_NPZ = OUT / "custom_mujoco_demo_with_robot.npz"

ROBOT_FRAME0_PLY = OUT / "robot_points_frame0.ply"
ROBOT_FRAME10_PLY = OUT / "robot_points_frame10.ply"
SCENE_ROBOT_FRAME0_PLY = OUT / "scene_robot_frame0_check.ply"
SCENE_ROBOT_FRAME10_PLY = OUT / "scene_robot_frame10_check.ply"

MAX_ROBOT_POINTS = 500
RNG = np.random.default_rng(123)

# 不采 link0，避免静态底座占掉太多 robot points。
# 重点保留会运动的机械臂和夹爪。
TARGET_BODIES = [
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "hand",
    "left_finger",
    "right_finger",
]


def write_ply(path, points, colors):
    points = np.asarray(points, dtype=np.float32)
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


def summarize_points(name, points):
    print(f"\n[{name}]")
    print("  shape:", points.shape)
    print("  min xyz:", points.min(axis=0).tolist())
    print("  max xyz:", points.max(axis=0).tolist())
    print("  mean xyz:", points.mean(axis=0).tolist())
    print("  x p01/p50/p99:", np.percentile(points[:, 0], [1, 50, 99]).tolist())
    print("  y p01/p50/p99:", np.percentile(points[:, 1], [1, 50, 99]).tolist())
    print("  z p01/p50/p99:", np.percentile(points[:, 2], [1, 50, 99]).tolist())


def get_name(model, obj_type, obj_id):
    name = mujoco.mj_id2name(model, obj_type, obj_id)
    return "" if name is None else name


def build_sample_records(model):
    """
    每个 record 是：
      {
        "gid": geom id,
        "body_name": body name,
        "local_vertex": mesh local vertex, shape (3,)
      }

    后面每一帧都用同一个 local vertex，通过当前 geom pose 变换到 base/world。
    这样 500 个 robot points 在时间上有对应关系。
    """
    body_to_records = {name: [] for name in TARGET_BODIES}

    mesh_geom_type = int(mujoco.mjtGeom.mjGEOM_MESH)

    for gid in range(model.ngeom):
        gtype = int(model.geom_type[gid])
        if gtype != mesh_geom_type:
            continue

        body_id = int(model.geom_bodyid[gid])
        body_name = get_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)

        if body_name not in body_to_records:
            continue

        mesh_id = int(model.geom_dataid[gid])
        if mesh_id < 0:
            continue

        vertadr = int(model.mesh_vertadr[mesh_id])
        vertnum = int(model.mesh_vertnum[mesh_id])

        verts = model.mesh_vert[vertadr: vertadr + vertnum].copy()

        for v in verts:
            body_to_records[body_name].append({
                "gid": gid,
                "body_name": body_name,
                "local_vertex": v.astype(np.float64),
            })

    nonempty = [b for b in TARGET_BODIES if len(body_to_records[b]) > 0]

    print("\n[Robot mesh records by body]")
    for b in TARGET_BODIES:
        print(f"  {b:14s}: {len(body_to_records[b])}")

    if len(nonempty) == 0:
        raise RuntimeError("No robot mesh vertices found for target bodies.")

    # 均衡采样：每个 body 分到接近相同数量的点，避免某个高密度 mesh 占满 500 点。
    records = []
    base_quota = MAX_ROBOT_POINTS // len(nonempty)
    remainder = MAX_ROBOT_POINTS % len(nonempty)

    for i, b in enumerate(nonempty):
        quota = base_quota + (1 if i < remainder else 0)
        pool = body_to_records[b]

        replace = len(pool) < quota
        idx = RNG.choice(len(pool), size=quota, replace=replace)
        for j in idx:
            records.append(pool[int(j)])

    RNG.shuffle(records)
    records = records[:MAX_ROBOT_POINTS]

    print("\n[Sampled robot records]")
    print("  total:", len(records))

    counts = {}
    for r in records:
        counts[r["body_name"]] = counts.get(r["body_name"], 0) + 1

    for b in TARGET_BODIES:
        if b in counts:
            print(f"  {b:14s}: {counts[b]}")

    return records


def set_qpos_from_action(model, data, q_arm, gripper_pos):
    # 清零后设置，避免 XML 默认状态影响。
    data.qpos[:] = 0.0

    # Franka arm joints: joint1~joint7 -> qpos 0~6
    data.qpos[0:7] = q_arm

    # Panda finger joints: qpos 7 and 8
    # action.json 的 gripper_positions 这里按每个 finger 的开合距离，单位 m。
    g = float(gripper_pos)
    g = max(0.0, min(0.04, g))
    if model.nq >= 9:
        data.qpos[7] = g
        data.qpos[8] = g

    mujoco.mj_forward(model, data)


def transform_records_to_world(data, records):
    points = np.zeros((len(records), 3), dtype=np.float32)

    for i, r in enumerate(records):
        gid = r["gid"]
        v_local = r["local_vertex"]

        xpos = data.geom_xpos[gid].astype(np.float64)
        xmat = data.geom_xmat[gid].reshape(3, 3).astype(np.float64)

        p_world = xpos + xmat @ v_local
        points[i] = p_world.astype(np.float32)

    return points


def main():
    print("XML_PATH:", XML_PATH)
    print("INPUT_NPZ:", INPUT_NPZ)
    print("ACTION_JSON:", ACTION_JSON)

    if not XML_PATH.exists():
        raise FileNotFoundError(XML_PATH)
    if not INPUT_NPZ.exists():
        raise FileNotFoundError(INPUT_NPZ)
    if not ACTION_JSON.exists():
        raise FileNotFoundError(ACTION_JSON)

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    with open(ACTION_JSON, "r") as f:
        action = json.load(f)

    joint_positions = np.asarray(action["joint_positions"], dtype=np.float64)
    gripper_positions = np.asarray(action.get("gripper_positions", [0.04] * 11), dtype=np.float64)

    if joint_positions.shape != (11, 7):
        raise ValueError(f"joint_positions should be (11, 7), got {joint_positions.shape}")
    if gripper_positions.shape != (11,):
        raise ValueError(f"gripper_positions should be (11,), got {gripper_positions.shape}")

    records = build_sample_records(model)

    robot_points_traj = []
    for t in range(11):
        set_qpos_from_action(model, data, joint_positions[t], gripper_positions[t])
        pts = transform_records_to_world(data, records)
        robot_points_traj.append(pts)

    robot_points_traj = np.stack(robot_points_traj, axis=0).astype(np.float32)

    print("\n[robot_points_traj]")
    print("  shape:", robot_points_traj.shape)
    print("  dtype:", robot_points_traj.dtype)

    summarize_points("robot frame 0", robot_points_traj[0])
    summarize_points("robot frame 10", robot_points_traj[-1])

    disp = np.linalg.norm(robot_points_traj[-1] - robot_points_traj[0], axis=1)
    print("\n[robot displacement frame10-frame0]")
    print("  min/max/mean:", float(disp.min()), float(disp.max()), float(disp.mean()))
    print("  p01/p50/p99:", np.percentile(disp, [1, 50, 99]).tolist())

    # 读取已有 demo npz，并追加 robot_points_traj
    old = np.load(INPUT_NPZ, allow_pickle=True)
    save_dict = {k: old[k] for k in old.files}
    save_dict["robot_points_traj"] = robot_points_traj
    save_dict["robot_point_body_names"] = np.array([r["body_name"] for r in records])
    save_dict["robot_source"] = np.array("mujoco_menagerie/franka_emika_panda/panda.xml")
    save_dict["robot_coordinate_frame"] = np.array("franka_base/link0")

    np.savez_compressed(OUTPUT_NPZ, **save_dict)

    # 保存检查 PLY
    red = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (MAX_ROBOT_POINTS, 1))
    blue = np.tile(np.array([[0, 80, 255]], dtype=np.uint8), (MAX_ROBOT_POINTS, 1))

    write_ply(ROBOT_FRAME0_PLY, robot_points_traj[0], red)
    write_ply(ROBOT_FRAME10_PLY, robot_points_traj[-1], blue)

    scene_points = save_dict["scene_points"].astype(np.float32)
    scene_colors = (save_dict["scene_colors"] * 255.0).clip(0, 255).astype(np.uint8)

    scene_robot_0_points = np.concatenate([scene_points, robot_points_traj[0]], axis=0)
    scene_robot_0_colors = np.concatenate([scene_colors, red], axis=0)

    scene_robot_10_points = np.concatenate([scene_points, robot_points_traj[-1]], axis=0)
    scene_robot_10_colors = np.concatenate([scene_colors, blue], axis=0)

    write_ply(SCENE_ROBOT_FRAME0_PLY, scene_robot_0_points, scene_robot_0_colors)
    write_ply(SCENE_ROBOT_FRAME10_PLY, scene_robot_10_points, scene_robot_10_colors)

    print("\nSaved:")
    print(" ", OUTPUT_NPZ)
    print(" ", ROBOT_FRAME0_PLY)
    print(" ", ROBOT_FRAME10_PLY)
    print(" ", SCENE_ROBOT_FRAME0_PLY)
    print(" ", SCENE_ROBOT_FRAME10_PLY)

    print("\n[DONE] robot_points_traj generated.")


if __name__ == "__main__":
    main()

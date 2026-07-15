import json
import numpy as np
import mujoco

# 复用你当前 render.py 里的真实初始化逻辑
import render


XML_PATH = "scene.xml"
OUTPUT_JSON = "action_move_blue_to_red_through_cubes.json"

NUM_STEPS = 11

ARM_JOINTS = [
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "joint7",
]

OUTPUT_JOINT_NAMES = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]


def get_joint_qpos(model, data, joint_name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid == -1:
        raise RuntimeError(f"Joint not found: {joint_name}")
    qadr = model.jnt_qposadr[jid]
    return float(data.qpos[qadr])


def set_joint_qpos(model, data, joint_name, value):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid == -1:
        raise RuntimeError(f"Joint not found: {joint_name}")
    qadr = model.jnt_qposadr[jid]
    data.qpos[qadr] = value


def get_arm_qpos(model, data):
    return np.array(
        [get_joint_qpos(model, data, name) for name in ARM_JOINTS],
        dtype=np.float64,
    )


def set_arm_qpos(model, data, q):
    for name, value in zip(ARM_JOINTS, q):
        set_joint_qpos(model, data, name, value)
    mujoco.mj_forward(model, data)


def get_body_pos(model, data, body_name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid == -1:
        raise RuntimeError(f"Body not found: {body_name}")
    return data.xpos[bid].copy()


def get_ee_body_id(model):
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    if ee_id == -1:
        ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link7")
    if ee_id == -1:
        raise RuntimeError("Cannot find EE body: hand or link7")
    return ee_id


def solve_ik_to_position(model, data, target_pos, max_iter=400):
    """
    只做末端位置 IK，不强制姿态。
    target_pos 是 world 坐标，单位 meter。

    返回 joint1~joint7 的目标关节角。
    """
    ee_id = get_ee_body_id(model)

    qpos_adrs = []
    dof_adrs = []
    ranges = []

    for jname in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid == -1:
            raise RuntimeError(f"Joint not found: {jname}")

        qpos_adrs.append(model.jnt_qposadr[jid])
        dof_adrs.append(model.jnt_dofadr[jid])
        ranges.append(model.jnt_range[jid].copy())

    ranges = np.asarray(ranges, dtype=np.float64)

    for _ in range(max_iter):
        mujoco.mj_forward(model, data)

        ee_pos = data.xpos[ee_id].copy()
        err = target_pos - ee_pos

        if np.linalg.norm(err) < 1e-3:
            break

        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)

        J = jacp[:, dof_adrs]

        damping = 1e-4
        dq = J.T @ np.linalg.solve(
            J @ J.T + damping * np.eye(3),
            err,
        )

        dq = np.clip(dq, -0.04, 0.04)

        for i, qadr in enumerate(qpos_adrs):
            data.qpos[qadr] += dq[i]
            data.qpos[qadr] = np.clip(
                data.qpos[qadr],
                ranges[i, 0],
                ranges[i, 1],
            )

    mujoco.mj_forward(model, data)

    final_ee_pos = data.xpos[ee_id].copy()
    print("IK target position:", target_pos)
    print("IK final EE position:", final_ee_pos)
    print("IK final error:", np.linalg.norm(target_pos - final_ee_pos))

    return get_arm_qpos(model, data)


def interpolate(q0, q1, n):
    """
    关节空间线性插值。
    """
    out = []
    for i in range(n):
        alpha = i / max(n - 1, 1)
        q = (1.0 - alpha) * q0 + alpha * q1
        out.append(q)
    return out


def build_three_point_trajectory(q_start, q_hit, q_goal, num_steps=11):
    """
    生成三段式轨迹：
        start -> hit cubes -> goal

    11 步时：
        0~5  : 从蓝盘上方移动到方块堆
        5~10 : 从方块堆移动到红盘上方

    第 5 步是碰撞方块的关键 waypoint。
    """
    assert num_steps >= 3

    first_count = num_steps // 2 + 1
    second_count = num_steps - first_count + 1

    part1 = interpolate(q_start, q_hit, first_count)
    part2 = interpolate(q_hit, q_goal, second_count)

    traj = part1 + part2[1:]

    return [[float(x) for x in q] for q in traj]


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # 1. 先恢复你当前场景里的真实初始姿态：蓝色盘子上方
    render.initialize_franka_pose(model, data)

    for _ in range(200):
        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)

    ee_id = get_ee_body_id(model)

    q_start = get_arm_qpos(model, data)
    ee_start_pos = data.xpos[ee_id].copy()

    right_plate_pos = get_body_pos(model, data, "right_plate")
    left_plate_pos = get_body_pos(model, data, "left_plate")

    cube_bottom_pos = get_body_pos(model, data, "cube_bottom")
    cube_middle_pos = get_body_pos(model, data, "cube_middle")
    cube_top_pos = get_body_pos(model, data, "cube_top")

    # 2. 计算当前末端相对蓝盘的高度。
    #    目标终点会保持同样高度到红盘上方。
    height_above_plate = float(ee_start_pos[2] - right_plate_pos[2])

    # 3. 中间碰撞目标：方块堆中间位置
    #
    # 注意：
    # 这里是故意让 hand 的目标位置压到方块堆附近。
    # 这样执行轨迹时，机械臂末端/夹爪会穿过方块堆，产生接触。
    #
    # 如果碰撞不明显，把 HIT_Z_OFFSET 调得更低，比如 -0.02。
    # 如果碰撞太剧烈，把 HIT_Z_OFFSET 调高，比如 0.05。
    HIT_Z_OFFSET = 0.00

    hit_pos = cube_middle_pos.copy()
    hit_pos[0] = cube_middle_pos[0]
    hit_pos[1] = cube_middle_pos[1]
    hit_pos[2] = cube_middle_pos[2] + HIT_Z_OFFSET

    # 4. 终点：红色盘子上方，保持和初始状态一样的离盘高度
    goal_pos = left_plate_pos.copy()
    goal_pos[2] += height_above_plate

    print("\n=== Key positions ===")
    print("EE start position:", ee_start_pos)
    print("Right plate position:", right_plate_pos)
    print("Left plate position:", left_plate_pos)
    print("Cube bottom position:", cube_bottom_pos)
    print("Cube middle position:", cube_middle_pos)
    print("Cube top position:", cube_top_pos)
    print("Height above plate used for goal:", height_above_plate)
    print("Hit target position:", hit_pos)
    print("Goal target position:", goal_pos)

    # 5. 从真实初始状态 IK 到方块堆中间
    set_arm_qpos(model, data, q_start)
    q_hit = solve_ik_to_position(model, data, hit_pos)

    # 6. 从 q_hit 继续 IK 到红盘上方
    set_arm_qpos(model, data, q_hit)
    q_goal = solve_ik_to_position(model, data, goal_pos)

    print("\n=== Joint states ===")
    print("q_start:", q_start)
    print("q_hit:", q_hit)
    print("q_goal:", q_goal)

    # 7. 生成 11 步轨迹：蓝盘上方 -> 碰方块 -> 红盘上方
    joint_positions = build_three_point_trajectory(
        q_start=q_start,
        q_hit=q_hit,
        q_goal=q_goal,
        num_steps=NUM_STEPS,
    )

    action = {
        "action_type": "joint_trajectory",
        "robot": "franka_panda",
        "unit": "rad",
        "num_steps": NUM_STEPS,
        "joint_names": OUTPUT_JOINT_NAMES,
        "joint_positions": joint_positions,
        "gripper_positions": [0.04 for _ in range(NUM_STEPS)],
        "description": (
            "Franka 11-step joint trajectory exported from current MuJoCo state. "
            "The trajectory starts above the blue plate, deliberately passes through "
            "the stacked cubes in the middle to create contact, and ends above the red plate. "
            "The gripper remains open."
        ),
        "waypoints": {
            "start": "above right/blue plate",
            "middle": "through stacked cubes, intended contact",
            "goal": "above left/red plate"
        },
        "notes": {
            "HIT_Z_OFFSET": HIT_Z_OFFSET,
            "unit": "meter for waypoint positions, rad for joint positions",
            "collision_intent": "The middle IK target is placed at cube_middle position to make the arm/gripper pass through the cube stack."
        }
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(action, f, indent=2)

    print(f"\nsaved {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
import os
import json
import math

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import mujoco
import numpy as np
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation as R


XML_PATH = "scene.xml"


def set_joint_qpos(model, data, joint_name, value):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid == -1:
        print(f"[warn] joint not found: {joint_name}")
        return

    qadr = model.jnt_qposadr[jid]
    data.qpos[qadr] = value


def set_ctrl_by_joint(model, data, joint_name, value):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid == -1:
        return

    for aid in range(model.nu):
        trnid = model.actuator_trnid[aid, 0]
        if trnid == jid:
            data.ctrl[aid] = value


def initialize_franka_pose(model, data):
    """
    用简单 IK 把 Franka 初始末端移动到蓝色盘子上方一段距离。
    目标：right_plate 上方约 25cm。
    """

    # 先给 Franka 一个比较自然的初始姿态
    init_q = {
        "joint1": 0.0,
        "joint2": -0.6,
        "joint3": 0.0,
        "joint4": -2.2,
        "joint5": 0.0,
        "joint6": 1.7,
        "joint7": 0.8,
        "finger_joint1": 0.035,
        "finger_joint2": 0.035,
    }

    for name, value in init_q.items():
        set_joint_qpos(model, data, name, value)

    mujoco.mj_forward(model, data)

    # 目标位置：蓝色盘子 right_plate 上方
    right_plate_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "right_plate"
    )
    if right_plate_id == -1:
        raise RuntimeError("找不到 body: right_plate")

    target_pos = data.xpos[right_plate_id].copy()
    target_pos[2] += 0.25   # 蓝色盘子上方 25cm

    # Franka 末端 body，优先用 hand
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    if ee_id == -1:
        ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link7")
    if ee_id == -1:
        raise RuntimeError("找不到 Franka 末端 body: hand 或 link7")

    # 只优化 7 个机械臂关节
    arm_joints = [
        "joint1", "joint2", "joint3", "joint4",
        "joint5", "joint6", "joint7"
    ]

    qpos_adrs = []
    dof_adrs = []
    ranges = []

    for jname in arm_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid == -1:
            raise RuntimeError(f"找不到 joint: {jname}")
        qpos_adrs.append(model.jnt_qposadr[jid])
        dof_adrs.append(model.jnt_dofadr[jid])
        ranges.append(model.jnt_range[jid].copy())

    ranges = np.array(ranges)

    # 简单 damped least-squares IK
    for _ in range(200):
        mujoco.mj_forward(model, data)

        ee_pos = data.xpos[ee_id].copy()
        err = target_pos - ee_pos

        if np.linalg.norm(err) < 1e-3:
            break

        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)

        J = jacp[:, dof_adrs]

        damping = 1e-4
        dq = J.T @ np.linalg.solve(
            J @ J.T + damping * np.eye(3),
            err
        )

        # 步长别太大，防止姿态跳飞
        dq = np.clip(dq, -0.05, 0.05)

        for i, qadr in enumerate(qpos_adrs):
            data.qpos[qadr] += dq[i]
            data.qpos[qadr] = np.clip(
                data.qpos[qadr],
                ranges[i, 0],
                ranges[i, 1]
            )

    # 夹爪打开
    set_joint_qpos(model, data, "finger_joint1", 0.035)
    set_joint_qpos(model, data, "finger_joint2", 0.035)

    # 同步 actuator ctrl，保持该姿态
    for jname in arm_joints + ["finger_joint1", "finger_joint2"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid == -1:
            continue
        qadr = model.jnt_qposadr[jid]
        set_ctrl_by_joint(model, data, jname, data.qpos[qadr])

    mujoco.mj_forward(model, data)

    print("Target above blue plate:", target_pos)
    print("Franka EE position:", data.xpos[ee_id])


def render_camera(model, data, camera_name, out_prefix):
    renderer = mujoco.Renderer(model, height=480, width=640)

    # RGB
    renderer.update_scene(data, camera=camera_name)
    rgb = renderer.render()
    imageio.imwrite(f"{out_prefix}_rgb.png", rgb)
    print(f"saved {out_prefix}_rgb.png")

    # Depth: float32，通常可按米理解
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera_name)
    depth = renderer.render()

    np.save(f"{out_prefix}_depth.npy", depth.astype(np.float32))

    # 16-bit depth PNG，单位：毫米，适合 PointWorld / OpenCV / RealSense 风格读取
    depth_mm = depth.copy()
    depth_mm[~np.isfinite(depth_mm)] = 0.0
    depth_mm = np.clip(depth_mm * 1000.0, 0, 65535).astype(np.uint16)
    imageio.imwrite(f"{out_prefix}_depth.png", depth_mm)

    # 可视化深度图，仅供肉眼检查，不能作为真实深度输入
    depth_vis = depth.copy()
    depth_vis[~np.isfinite(depth_vis)] = 0.0
    valid = depth_vis[depth_vis > 0]

    if valid.size > 0:
        d_min = np.percentile(valid, 1)
        d_max = np.percentile(valid, 99)
        depth_vis = np.clip(depth_vis, d_min, d_max)
        depth_vis = (depth_vis - d_min) / (d_max - d_min + 1e-8)
        depth_vis = (depth_vis * 255).astype(np.uint8)
    else:
        depth_vis = np.zeros_like(depth_vis, dtype=np.uint8)

    imageio.imwrite(f"{out_prefix}_depth_vis.png", depth_vis)

    print(f"saved {out_prefix}_depth.npy")
    print(f"saved {out_prefix}_depth.png as uint16 millimeter depth")
    print(f"saved {out_prefix}_depth_vis.png")
    print(
        f"{camera_name} depth meter min/max:",
        float(np.nanmin(depth)),
        float(np.nanmax(depth)),
    )

    renderer.close()


# ============================================================
# Camera parameter export for PointWorld / OpenCV
# ============================================================

def make_transform(rotation, translation):
    """
    构造 4x4 齐次变换矩阵。

    rotation:
        3x3 rotation matrix.
    translation:
        3D translation vector, unit: meter.
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def matrix_to_list(x):
    """
    JSON 不能直接保存 numpy array，所以统一转成普通 Python list。
    """
    return np.asarray(x, dtype=np.float64).tolist()


def check_rotation_matrix(R, name, atol=1e-6):
    """
    检查 R 是否是合法旋转矩阵：
    1. R.T @ R 是否接近 I
    2. det(R) 是否接近 1
    """
    R = np.asarray(R, dtype=np.float64)
    I = np.eye(3, dtype=np.float64)

    RtR = R.T @ R
    orthogonal_error = float(np.linalg.norm(RtR - I))
    det_R = float(np.linalg.det(R))

    ok_orthogonal = bool(np.allclose(RtR, I, atol=atol))
    ok_det_is_1 = bool(np.isclose(det_R, 1.0, atol=atol))

    if not ok_orthogonal or not ok_det_is_1:
        print(f"[warn] rotation check failed: {name}")
        print(f"       orthogonal_error = {orthogonal_error}")
        print(f"       det(R) = {det_R}")

    return {
        "name": name,
        "orthogonal_error": orthogonal_error,
        "det": det_R,
        "ok_orthogonal": ok_orthogonal,
        "ok_det_is_1": ok_det_is_1,
    }


def check_inverse_transform(T, T_inv, name, atol=1e-6):
    """
    检查 T_inv 是否真的是 T 的逆矩阵。
    """
    T = np.asarray(T, dtype=np.float64)
    T_inv = np.asarray(T_inv, dtype=np.float64)
    I = np.eye(4, dtype=np.float64)

    left_error = float(np.linalg.norm(T @ T_inv - I))
    right_error = float(np.linalg.norm(T_inv @ T - I))

    ok_left = bool(np.allclose(T @ T_inv, I, atol=atol))
    ok_right = bool(np.allclose(T_inv @ T, I, atol=atol))

    if not ok_left or not ok_right:
        print(f"[warn] inverse check failed: {name}")
        print(f"       ||T @ T_inv - I|| = {left_error}")
        print(f"       ||T_inv @ T - I|| = {right_error}")

    return {
        "name": name,
        "left_error": left_error,
        "right_error": right_error,
        "ok_left": ok_left,
        "ok_right": ok_right,
    }


def get_body_T_world(model, data, body_name):
    """
    从 MuJoCo body pose 读取 T_world_body。

    T_world_body 的含义：
        body frame -> world frame

    即：
        p_world = T_world_body @ p_body

    注意：
        平移单位是 meter。
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id == -1:
        raise RuntimeError(f"Body not found: {body_name}")

    body_pos_world = data.xpos[body_id].copy()
    body_R_world = data.xmat[body_id].reshape(3, 3).copy()

    T_world_body = make_transform(body_R_world, body_pos_world)
    return T_world_body


def compute_intrinsic_from_mujoco_fovy(model, camera_name, width=640, height=480):
    """
    由 MuJoCo camera 的 fovy 计算 pinhole camera 内参。

    fy = (height / 2) / tan(fovy / 2)
    fx = fy
    cx = (width - 1) / 2
    cy = (height - 1) / 2
    K = [[fx, 0, cx],
         [0, fy, cy],
         [0, 0, 1]]
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id == -1:
        raise RuntimeError(f"Camera not found: {camera_name}")

    fovy_deg = float(model.cam_fovy[cam_id])
    fovy_rad = math.radians(fovy_deg)

    fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
    fx = fy
    cx = (width - 1.0) / 2.0
    cy = (height - 1.0) / 2.0

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return {
        "fovy_deg": fovy_deg,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "K": K,
    }


def compute_camera_extrinsics_opencv(model, data, camera_name, T_base_world=None):
    """
    计算并保存清晰命名的相机外参。

    MuJoCo/OpenGL camera frame:
        x right, y up, z backward

    OpenCV optical camera frame:
        x right, y down, z forward

    MuJoCo 给出的原始相机 pose 是：
        T_world_cam_gl

    它的含义是：
        OpenGL camera frame -> world frame

        p_world = T_world_cam_gl @ p_cam_gl

    为了转成 OpenCV optical frame，使用：

        S_gl_to_cv = diag([1, -1, -1, 1])

    因为：
        p_cam_gl = S_gl_to_cv @ p_cam_cv

    所以：
        p_world = T_world_cam_gl @ S_gl_to_cv @ p_cam_cv

    因此：
        T_world_cam = T_world_cam_gl @ S_gl_to_cv

    其中 T_world_cam 的含义是：
        OpenCV optical camera frame -> world frame

        p_world = T_world_cam @ p_cam_cv

    然后：
        T_cam_world = inv(T_world_cam)

    robot/base 相关：
        如果 base frame == world frame:
            T_base_cam = T_world_cam

        如果 base frame != world frame:
            T_base_world 是 world frame -> base frame 的变换

            p_base = T_base_world @ p_world

            T_base_cam = T_base_world @ T_world_cam

    T_base_cam 的含义是：
        OpenCV optical camera frame -> robot base frame

        p_base = T_base_cam @ p_cam_cv

    T_cam_base = inv(T_base_cam)
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id == -1:
        raise RuntimeError(f"Camera not found: {camera_name}")

    # --------------------------------------------------------
    # 1. MuJoCo 原始相机 pose: OpenGL camera frame -> world
    # --------------------------------------------------------
    cam_pos_world = data.cam_xpos[cam_id].copy()  # meter
    cam_R_world_gl = data.cam_xmat[cam_id].reshape(3, 3).copy()

    # T_world_cam_gl:
    #   OpenGL camera frame -> world frame
    #   只用于调试，不要直接当成 PointWorld/OpenCV 外参。
    T_world_cam_gl = make_transform(cam_R_world_gl, cam_pos_world)

    # --------------------------------------------------------
    # 2. OpenGL camera frame -> OpenCV optical frame
    # --------------------------------------------------------
    S_gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])

    # T_world_cam:
    #   OpenCV optical camera frame -> world frame
    T_world_cam = T_world_cam_gl @ S_gl_to_cv

    # T_cam_world:
    #   world frame -> OpenCV optical camera frame
    T_cam_world = np.linalg.inv(T_world_cam)

    # --------------------------------------------------------
    # 3. 相机相对于 robot/base frame 的外参
    # --------------------------------------------------------
    if T_base_world is None:
        # base frame == world frame
        T_base_cam = T_world_cam.copy()
    else:
        # T_base_world:
        #   world frame -> robot base frame
        #
        # T_base_cam:
        #   OpenCV optical camera frame -> robot base frame
        T_base_cam = T_base_world @ T_world_cam

    # T_cam_base:
    #   robot base frame -> OpenCV optical camera frame
    T_cam_base = np.linalg.inv(T_base_cam)

    # --------------------------------------------------------
    # 4. 检查旋转矩阵和逆矩阵
    # --------------------------------------------------------
    checks = {
        "R_world_cam_gl": check_rotation_matrix(
            T_world_cam_gl[:3, :3],
            f"{camera_name}.R_world_cam_gl",
        ),
        "R_world_cam": check_rotation_matrix(
            T_world_cam[:3, :3],
            f"{camera_name}.R_world_cam_opencv",
        ),
        "T_cam_world_is_inverse_of_T_world_cam": check_inverse_transform(
            T_world_cam,
            T_cam_world,
            f"{camera_name}.T_cam_world",
        ),
        "T_cam_base_is_inverse_of_T_base_cam": check_inverse_transform(
            T_base_cam,
            T_cam_base,
            f"{camera_name}.T_cam_base",
        ),
    }

    return {
        "T_world_cam_gl": T_world_cam_gl,
        "T_world_cam": T_world_cam,
        "T_cam_world": T_cam_world,
        "T_base_cam": T_base_cam,
        "T_cam_base": T_cam_base,
        "checks": checks,
    }


def export_cameras_json(
    model,
    data,
    camera_names=("cam_left", "cam_right"),
    width=640,
    height=480,
    output_path="cameras.json",
    base_body_name="link0",
    base_is_world=False,
):
    """
    导出适合 PointWorld / OpenCV 使用的 cameras.json。

    输出内容：
        - intrinsic:
            fx, fy, cx, cy, K

        - mujoco_raw/T_world_cam_gl:
            MuJoCo/OpenGL 原始 camera-to-world
            仅用于调试，不要直接作为 PointWorld/OpenCV 外参。

        - extrinsic/T_world_cam:
            OpenCV optical camera frame -> world frame

        - extrinsic/T_cam_world:
            world frame -> OpenCV optical camera frame

        - extrinsic/T_base_cam:
            OpenCV optical camera frame -> robot/base frame

        - extrinsic/T_cam_base:
            robot/base frame -> OpenCV optical camera frame
    """

    # --------------------------------------------------------
    # 1. 确定 base frame
    # --------------------------------------------------------
    if base_is_world:
        # robot/base frame 和 MuJoCo world frame 相同
        T_world_base = np.eye(4, dtype=np.float64)
        T_base_world = np.eye(4, dtype=np.float64)
        base_note = "base frame is identical to MuJoCo world frame"
    else:
        if base_body_name is None:
            raise ValueError("base_body_name cannot be None when base_is_world=False")

        # T_world_base:
        #   robot base frame -> world frame
        T_world_base = get_body_T_world(model, data, base_body_name)

        # T_base_world:
        #   world frame -> robot base frame
        T_base_world = np.linalg.inv(T_world_base)

        base_note = (
            f"base frame is MuJoCo body '{base_body_name}'; "
            "T_base_world = inv(T_world_base)"
        )

    cameras = {}

    for camera_name in camera_names:
        intrinsic = compute_intrinsic_from_mujoco_fovy(
            model,
            camera_name,
            width=width,
            height=height,
        )

        extrinsic = compute_camera_extrinsics_opencv(
            model,
            data,
            camera_name,
            T_base_world=T_base_world,
        )

        cameras[camera_name] = {
            "camera_name": camera_name,
            "width": width,
            "height": height,
            "fovy_deg": intrinsic["fovy_deg"],
            "intrinsic": {
                "fx": intrinsic["fx"],
                "fy": intrinsic["fy"],
                "cx": intrinsic["cx"],
                "cy": intrinsic["cy"],
                "K": matrix_to_list(intrinsic["K"]),
            },
            "extrinsic": {
                "unit": "meter",
                "convention": "OpenCV optical frame: x right, y down, z forward",

                # T_world_cam:
                #   OpenCV optical camera frame -> world frame
                #   p_world = T_world_cam @ p_cam_cv
                "T_world_cam": matrix_to_list(extrinsic["T_world_cam"]),

                # T_cam_world:
                #   world frame -> OpenCV optical camera frame
                #   p_cam_cv = T_cam_world @ p_world
                "T_cam_world": matrix_to_list(extrinsic["T_cam_world"]),

                # T_base_cam:
                #   OpenCV optical camera frame -> robot/base frame
                #   p_base = T_base_cam @ p_cam_cv
                "T_base_cam": matrix_to_list(extrinsic["T_base_cam"]),

                # T_cam_base:
                #   robot/base frame -> OpenCV optical camera frame
                #   p_cam_cv = T_cam_base @ p_base
                "T_cam_base": matrix_to_list(extrinsic["T_cam_base"]),
            },
            "mujoco_raw": {
                "convention": "MuJoCo/OpenGL camera frame: x right, y up, z backward",

                # T_world_cam_gl:
                #   MuJoCo/OpenGL camera frame -> world frame
                #   仅用于调试，不要直接作为 PointWorld/OpenCV 外参。
                "T_world_cam_gl": matrix_to_list(extrinsic["T_world_cam_gl"]),
            },
            "checks": extrinsic["checks"],
        }

    output = {
        "image_size": {
            "width": width,
            "height": height,
        },
        "coordinate_conventions": {
            "mujoco_gl_camera": "x right, y up, z backward",
            "opencv_camera": "x right, y down, z forward",
            "world": "MuJoCo world frame",
            "base": "robot base frame",
            "base_note": base_note,
        },
        "base_transform": {
            "unit": "meter",

            # T_world_base:
            #   robot/base frame -> world frame
            "T_world_base": matrix_to_list(T_world_base),

            # T_base_world:
            #   world frame -> robot/base frame
            "T_base_world": matrix_to_list(T_base_world),
        },
        "cameras": cameras,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"saved {output_path}")


def print_body_pos(model, data, body_name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid == -1:
        print(f"[warn] body not found: {body_name}")
        return
    print(f"{body_name}:", data.xpos[bid])



def get_franka_ee_state(model, data):
    """
    读取当前图像对应时刻的 Franka 末端状态。

    返回:
        state = [x, y, z, roll, pitch, yaw, gripper]

    坐标系:
        - x, y, z 为 hand 相对于机器人基座 link0 的位置，单位 meter
        - roll, pitch, yaw 为 hand 相对于 link0 的 XYZ 欧拉角，单位 radian
        - gripper 为 finger_joint1 的当前开度，单位 meter
    """
    hand_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "hand"
    )
    base_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "link0"
    )
    finger_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"
    )

    if hand_id == -1:
        raise RuntimeError("找不到 Franka 末端 body: hand")
    if base_id == -1:
        raise RuntimeError("找不到 Franka 基座 body: link0")
    if finger_id == -1:
        raise RuntimeError("找不到夹爪 joint: finger_joint1")

    # hand 和 link0 在 MuJoCo world 坐标系中的位姿
    p_world_hand = data.xpos[hand_id].copy()
    R_world_hand = data.xmat[hand_id].reshape(3, 3).copy()

    p_world_base = data.xpos[base_id].copy()
    R_world_base = data.xmat[base_id].reshape(3, 3).copy()

    # world -> robot base(link0)
    p_base_hand = R_world_base.T @ (p_world_hand - p_world_base)
    R_base_hand = R_world_base.T @ R_world_hand

    # MuJoCo 旋转矩阵转换为 XYZ 欧拉角
    roll, pitch, yaw = R.from_matrix(R_base_hand).as_euler(
        "xyz", degrees=False
    )

    finger_qadr = model.jnt_qposadr[finger_id]
    gripper = float(data.qpos[finger_qadr])

    state = np.array(
        [
            p_base_hand[0],
            p_base_hand[1],
            p_base_hand[2],
            roll,
            pitch,
            yaw,
            gripper,
        ],
        dtype=np.float64,
    )

    return state


def save_smolvla_state(state, output_path="smolvla_state.json"):
    """保存当前图像对应的 SmolVLA state，便于单步推理测试。"""
    output = {
        "coordinate_frame": "robot_base_link0",
        "state_names": [
            "x",
            "y",
            "z",
            "roll",
            "pitch",
            "yaw",
            "gripper",
        ],
        "state": state.tolist(),
        "units": {
            "position": "meter",
            "rotation": "radian",
            "gripper": "meter",
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"saved {output_path}")


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    initialize_franka_pose(model, data)

    # 让方块稳定一下，Franka 有控制目标，不会直接乱掉
    for _ in range(800):
        mujoco.mj_step(model, data)

    # 读取与即将保存的左右图像完全对应的 Franka 末端状态
    smolvla_state = get_franka_ee_state(model, data)

    print("\n=== SmolVLA State (robot base: link0) ===")
    print("x y z roll pitch yaw gripper")
    print(" ".join(f"{v:.8f}" for v in smolvla_state))
    print("--state " + " ".join(f"{v:.8f}" for v in smolvla_state))

    save_smolvla_state(
        smolvla_state,
        output_path="smolvla_state.json",
    )

    # 采集左右相机 RGB-D
    render_camera(model, data, "cam_left", "left_camera")
    render_camera(model, data, "cam_right", "right_camera")

    # 导出 PointWorld/OpenCV 风格相机参数
    export_cameras_json(
        model,
        data,
        camera_names=("cam_left", "cam_right"),
        width=640,
        height=480,
        output_path="cameras.json",

        # 当前使用 Franka，base body 通常是 link0
        # 如果你想让 base frame 等于 MuJoCo world frame，则把 base_is_world 改成 True。
        base_body_name="link0",
        base_is_world=False,
    )

    print("\n=== World Positions ===")
    for name in [
        "link0",
        "link7",
        "hand",
        "left_plate",
        "cube_bottom",
        "cube_middle",
        "cube_top",
        "right_plate",
    ]:
        print_body_pos(model, data, name)

    


if __name__ == "__main__":
    main()

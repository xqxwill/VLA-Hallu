from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML_PATH_FILE = ROOT / "data" / "mujoco_xml_path.txt"

if not XML_PATH_FILE.exists():
    raise FileNotFoundError(
        f"Missing {XML_PATH_FILE}. Please write your MuJoCo XML path into it."
    )

XML_PATH = Path(XML_PATH_FILE.read_text().strip())
print("XML_PATH:", XML_PATH)
print("exists:", XML_PATH.exists())

if not XML_PATH.exists():
    raise FileNotFoundError(XML_PATH)

try:
    import mujoco
except Exception as e:
    print("[ERROR] Failed to import mujoco.")
    print("Please activate your MuJoCo environment first.")
    raise e

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print("\n[Model basic]")
print("nq:", model.nq)
print("nv:", model.nv)
print("nbody:", model.nbody)
print("njnt:", model.njnt)
print("ngeom:", model.ngeom)
print("nmesh:", model.nmesh)

print("\n[Joints]")
for jid in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    name = name if name is not None else ""
    jtype = int(model.jnt_type[jid])
    qposadr = int(model.jnt_qposadr[jid])
    dofadr = int(model.jnt_dofadr[jid])
    rng = model.jnt_range[jid].tolist()
    print(
        f"{jid:3d}  name={name:30s} "
        f"type={jtype} qposadr={qposadr:3d} dofadr={dofadr:3d} "
        f"range={np.round(rng, 4).tolist()}"
    )

print("\n[Bodies]")
for bid in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
    name = name if name is not None else ""
    parent = int(model.body_parentid[bid])
    pos = data.xpos[bid].tolist()
    print(
        f"{bid:3d}  name={name:30s} "
        f"parent={parent:3d} xpos={np.round(pos, 4).tolist()}"
    )

print("\n[Geoms]")
for gid in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    name = name if name is not None else ""
    body_id = int(model.geom_bodyid[gid])
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    body_name = body_name if body_name is not None else ""
    gtype = int(model.geom_type[gid])
    meshid = int(model.geom_dataid[gid])
    rgba = model.geom_rgba[gid]
    size = model.geom_size[gid]
    print(
        f"{gid:3d}  name={name:30s} "
        f"body={body_name:25s} type={gtype:2d} meshid={meshid:3d} "
        f"size={np.round(size, 4).tolist()} "
        f"rgba={np.round(rgba, 3).tolist()}"
    )

print("\n[Meshes]")
for mid in range(model.nmesh):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
    name = name if name is not None else ""
    vertadr = int(model.mesh_vertadr[mid])
    vertnum = int(model.mesh_vertnum[mid])
    faceadr = int(model.mesh_faceadr[mid])
    facenum = int(model.mesh_facenum[mid])
    print(
        f"{mid:3d}  name={name:30s} "
        f"vertnum={vertnum:6d} vertadr={vertadr:6d} "
        f"facenum={facenum:6d} faceadr={faceadr:6d}"
    )

print("\n[Guess arm joint qpos addresses]")
candidate_joint_names = [
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7",
    "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
    "panda_joint5", "panda_joint6", "panda_joint7",
]
for jname in candidate_joint_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid >= 0:
        qadr = int(model.jnt_qposadr[jid])
        print(f"found {jname:20s} jid={jid:3d} qposadr={qadr:3d}")

print("\n[DONE] MuJoCo model check finished.")

from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
URDF_PATH = ROOT / "robot" / "xarm6_with_gripper.urdf"


def main():
    if not URDF_PATH.exists():
        raise FileNotFoundError(f"URDF not found: {URDF_PATH}")

    tree = ET.parse(URDF_PATH)
    root = tree.getroot()

    print("=" * 80)
    print("URDF:", URDF_PATH)
    print("Robot name:", root.attrib.get("name", "UNKNOWN"))

    links = []
    for link in root.findall("link"):
        links.append(link.attrib["name"])

    print("=" * 80)
    print(f"Links: {len(links)}")
    for name in links:
        print("  ", name)

    joints = []
    movable_joints = []
    fixed_joints = []

    for joint in root.findall("joint"):
        name = joint.attrib.get("name")
        jtype = joint.attrib.get("type")
        parent = joint.find("parent").attrib.get("link") if joint.find("parent") is not None else None
        child = joint.find("child").attrib.get("link") if joint.find("child") is not None else None

        joints.append((name, jtype, parent, child))

        if jtype == "fixed":
            fixed_joints.append((name, parent, child))
        else:
            movable_joints.append((name, jtype, parent, child))

    print("=" * 80)
    print(f"Joints: {len(joints)}")
    for name, jtype, parent, child in joints:
        print(f"  {name:35s} type={jtype:12s} parent={parent} child={child}")

    print("=" * 80)
    print(f"Movable joints: {len(movable_joints)}")
    for name, jtype, parent, child in movable_joints:
        print(f"  {name:35s} type={jtype:12s} parent={parent} child={child}")

    print("=" * 80)
    print(f"Fixed joints: {len(fixed_joints)}")
    for name, parent, child in fixed_joints:
        print(f"  {name:35s} parent={parent} child={child}")

    mesh_files = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if filename:
            mesh_files.append(filename)

    print("=" * 80)
    print(f"Mesh references: {len(mesh_files)}")
    for filename in mesh_files:
        print("  ", filename)

    print("=" * 80)
    print("Important next-step hints:")
    print("1. For xArm6, main arm joints should usually be joint1 ... joint6.")
    print("2. TCP / end-effector link is often link_tcp or a gripper tip link.")
    print("3. If mesh paths start with package://, we need the corresponding xarm_description/meshes folder later.")


if __name__ == "__main__":
    main()
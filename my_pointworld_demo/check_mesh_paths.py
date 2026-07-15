from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
URDF_PATH = ROOT / "robot" / "xarm6_with_gripper.urdf"
ROBOT_DIR = ROOT / "robot"


def resolve_mesh_path(filename: str) -> Path:
    if filename.startswith("package://xarm_description/"):
        rel = filename.replace("package://xarm_description/", "xarm_description/")
        return ROBOT_DIR / rel

    if filename.startswith("file://"):
        return Path(filename.replace("file://", ""))

    return (URDF_PATH.parent / filename).resolve()


def main():
    tree = ET.parse(URDF_PATH)
    root = tree.getroot()

    mesh_files = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if filename:
            mesh_files.append(filename)

    print("=" * 80)
    print(f"URDF: {URDF_PATH}")
    print(f"Total mesh references: {len(mesh_files)}")

    missing = []
    existing = []

    for filename in mesh_files:
        resolved = resolve_mesh_path(filename)
        ok = resolved.exists()
        if ok:
            existing.append(resolved)
            status = "OK"
        else:
            missing.append((filename, resolved))
            status = "MISSING"

        print(f"[{status}] {filename}")
        print(f"       -> {resolved}")

    print("=" * 80)
    print(f"Existing: {len(existing)}")
    print(f"Missing:  {len(missing)}")

    if missing:
        print("=" * 80)
        print("Missing files:")
        for original, resolved in missing:
            print(original)
            print(" ->", resolved)
    else:
        print("All mesh references are resolved successfully.")


if __name__ == "__main__":
    main()
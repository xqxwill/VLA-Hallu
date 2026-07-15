from pathlib import Path
import time
import numpy as np
import viser


ROOT = Path(__file__).resolve().parent
# PLY_PATH = ROOT / "merged_scene_robot_rough.ply"
# PLY_PATH = ROOT / "cam0_scene_robot_rough.ply"
# PLY_PATH = ROOT / "cam1_scene_robot_rough.ply"
PLY_PATH = ROOT / "custom_single_view_demo_check.ply"

def read_ascii_ply_xyzrgb(path):
    with open(path, "r") as f:
        first = f.readline().strip()
        if first != "ply":
            raise ValueError(f"{path} is not a PLY file")

        n = None
        while True:
            line = f.readline().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break

        data = np.loadtxt(f, max_rows=n)

    xyz = data[:, :3].astype(np.float32)

    if data.shape[1] >= 6:
        rgb = data[:, 3:6].astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)

    return xyz, rgb


def main():
    xyz, rgb = read_ascii_ply_xyzrgb(PLY_PATH)

    print("Loaded:", PLY_PATH)
    print("points:", len(xyz))
    print("xyz min:", xyz.min(axis=0))
    print("xyz max:", xyz.max(axis=0))

    server = viser.ViserServer(port=8080)

    server.scene.add_point_cloud(
        name="/merged_scene_robot_rough",
        points=xyz,
        colors=rgb,
        point_size=0.003,
    )

    # 坐标轴：红 X，绿 Y，蓝 Z
    server.scene.add_frame(
        name="/xarm_base_frame",
        axes_length=0.15,
        axes_radius=0.005,
    )

    print("Viser is running on port 8080.")
    print("In VS Code, forward port 8080 and open it in browser.")
    print("Press Ctrl+C to stop.")

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
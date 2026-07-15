from pathlib import Path
import importlib.util

POINTWORLD_ROOT = Path("/wuqingyaoa800/XQX/P/PointWorld")

print("POINTWORLD_ROOT:", POINTWORLD_ROOT)
print("exists:", POINTWORLD_ROOT.exists())

print("\n[1] Find URDF files under PointWorld/assets")
assets = POINTWORLD_ROOT / "assets"
if not assets.exists():
    print("[ERROR] assets folder not found:", assets)
else:
    urdfs = sorted(assets.rglob("*.urdf"))
    for p in urdfs:
        name = str(p).lower()
        mark = ""
        if "franka" in name or "panda" in name or "robotiq" in name:
            mark = "  <== candidate"
        print(p, mark)

print("\n[2] Check Python packages")
packages = [
    "numpy",
    "scipy",
    "trimesh",
    "urdfpy",
    "yourdfpy",
    "open3d",
]
for pkg in packages:
    ok = importlib.util.find_spec(pkg) is not None
    print(f"{pkg:10s}:", "OK" if ok else "MISSING")

print("\n[DONE]")

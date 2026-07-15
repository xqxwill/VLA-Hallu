import os
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import mujoco
import numpy as np
import imageio.v2 as imageio

xml = """
<mujoco model="table_scene">
  <visual>
    <quality shadowsize="2048"/>
    <map znear="0.01" zfar="10"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.2 0.2 0.2" rgb2="0.3 0.3 0.3"
             width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="4 4"/>
    <material name="table_mat" rgba="0.55 0.32 0.18 1"/>
    <material name="red_mat" rgba="0.9 0.1 0.1 1"/>
    <material name="blue_mat" rgba="0.1 0.2 0.9 1"/>
  </asset>

  <worldbody>
    <light pos="0 -3 3" dir="0 1 -1" directional="true"/>

    <geom name="floor" type="plane" size="3 3 0.1" material="grid_mat"/>

    <!-- 桌面 -->
    <geom name="table_top" type="box"
          pos="0 0 0.75"
          size="0.6 0.4 0.04"
          material="table_mat"/>

    <!-- 桌腿 -->
    <geom type="box" pos="0.5 0.3 0.35" size="0.04 0.04 0.35" material="table_mat"/>
    <geom type="box" pos="-0.5 0.3 0.35" size="0.04 0.04 0.35" material="table_mat"/>
    <geom type="box" pos="0.5 -0.3 0.35" size="0.04 0.04 0.35" material="table_mat"/>
    <geom type="box" pos="-0.5 -0.3 0.35" size="0.04 0.04 0.35" material="table_mat"/>

    <!-- 桌上物体 -->
    <body name="red_cube" pos="0.15 0.05 0.84">
      <geom type="box" size="0.06 0.06 0.06" material="red_mat"/>
    </body>

    <body name="blue_ball" pos="-0.18 -0.08 0.86">
      <geom type="sphere" size="0.06" material="blue_mat"/>
    </body>

    <!-- 固定相机，看向桌面 -->
    <camera name="cam_table"
            pos="0.8 -1.0 1.3"
            xyaxes="1 0.8 0  -0.35 0.45 0.82"/>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data, camera="cam_table")
rgb = renderer.render()

imageio.imwrite("table_rgb.png", rgb)
print("saved table_rgb.png")
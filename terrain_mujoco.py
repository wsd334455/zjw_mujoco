import mujoco
import numpy as np
import random

filename = "pit_terrain_floating.xml"
box_width, box_length = 0.8, 1.0
border_h = 0.05

# 定义半尺寸 (注意：MuJoCo size 是半长)

size_A = [0.015, 0.015, 0.015] 

size_B = [0.025, 0.025, 0.025]  

num_blocks = 300
ratio_A = 0.4

# 1. 预先生成配置并打乱
configs = []
for i in range(num_blocks):
    if i < int(num_blocks * ratio_A):
        configs.append({'size': size_A, 'color': "0.4 0.5 0.6 1"})
    else:
        configs.append({'size': size_B, 'color': "0.6 0.7 0.8 1"})

random.shuffle(configs)

# 2. 构建模拟用的临时模型 (用于沉降)
xml_temp = f"""
<mujoco>
    <worldbody>
        <light pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
        <geom name="floor" type="plane" size="2 2 0.1" rgba=".9 .9 .9 1"/>
        <geom name="wall_n" type="box" size="{box_length/2} 0.02 {border_h/2}" pos="0 {box_width/2} {border_h/2}" rgba="0.3 0.3 0.3 1"/>
        <geom name="wall_s" type="box" size="{box_length/2} 0.02 {border_h/2}" pos="0 {-box_width/2} {border_h/2}" rgba="0.3 0.3 0.3 1"/>
        <geom name="wall_e" type="box" size="0.02 {box_width/2} {border_h/2}" pos="{box_length/2} 0 {border_h/2}" rgba="0.3 0.3 0.3 1"/>
        <geom name="wall_w" type="box" size="0.02 {box_width/2} {border_h/2}" pos="{-box_length/2} 0 {border_h/2}" rgba="0.3 0.3 0.3 1"/>
"""

for i, cfg in enumerate(configs):
    x = np.random.uniform(-box_length/2 + 0.1, box_length/2 - 0.1)
    y = np.random.uniform(-box_width/2 + 0.1, box_width/2 - 0.1)
    z = 0.2 + i * 0.06 
    r, p, yaw = np.random.uniform(-1.2, 1.2, 3)
    
    xml_temp += f"""
        <body name="block_{i}" pos="{x} {y} {z}" euler="{r} {p} {yaw}">
            <freejoint/>
            <geom type="box" size="{" ".join(map(str, cfg['size']))}" rgba="{cfg['color']}" mass="0.2" friction="1.2 0.05 0.01"/>
        </body>"""

xml_temp += "    </worldbody></mujoco>"

# 3. 运行物理模拟获取沉降后的位置
model = mujoco.MjModel.from_xml_string(xml_temp)
data = mujoco.MjData(model)
print("正在模拟沉降以获得自然堆叠布局...")
for _ in range(4000):
    mujoco.mj_step(model, data)

# 4. 导出为“可移动”的模型文件
output_xml = xml_temp.split("<body")[0]

for i in range(num_blocks):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"block_{i}")
    pos = data.xpos[body_id]
    quat = data.xquat[body_id]
    
    s = configs[i]['size']
    color = configs[i]['color']
    
    if pos[2] > 0.005: 
        size_str = f"{s[0]} {s[1]} {s[2]}"
        quat_str = f"{quat[0]:.4f} {quat[1]:.4f} {quat[2]:.4f} {quat[3]:.4f}"
        pos_str = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
        
        # 核心改动：将 geom 放入带有 freejoint 的 body 中
        output_xml += f"""
        <body name="movable_block_{i}" pos="{pos_str}" quat="{quat_str}">
            <freejoint/>
            <geom type="box" size="{size_str}" rgba="{color}" friction="1.5 0.05 0.01" mass="0.2"/>
        </body>"""

output_xml += "    </worldbody>\n</mujoco>"

with open(filename, "w") as f:
    f.write(output_xml)

print(f"成功导出可移动地形！文件：{filename}")

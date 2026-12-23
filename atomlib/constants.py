# -*- coding: utf-8 -*-
"""全项目共享常量：场景真值、机器人参数、传感器规格、坐标对齐。

数据来源：
- 场景真值：docs/handover/工厂场景与障碍物设置交接说明.md
- 对齐变换：factory_slam/maps/factory_map_verify.json（场景真值校验产物）
- 激光规格：factory_slam/config/pointcloud_to_laserscan_factory.yaml
"""

import os

# ---- 场景真值（世界系，米）----
WALL_X = (-2.0, 8.0)          # 厂房外墙 x 范围
WALL_Y = (-3.0, 3.0)          # 厂房外墙 y 范围
ROOM_CENTER_WORLD = (3.0, 0.0)

# 静态障碍物包围盒 (xmin, xmax, ymin, ymax)
SHELF1 = (1.0, 3.0, 1.25, 1.75)
SHELF2 = (4.0, 6.0, -1.25, -0.75)
MOVING_OBSTACLE_HOME = (2.5, 3.5, 0.12, 0.62)   # 动态障碍初始位（静止时）

# ---- map ↔ world 对齐（verify_map.json 实测值）----
# world -> map: p_map = R(THETA) @ (p_world - ROOM_CENTER_WORLD) + ROOM_CENTER_IN_MAP
# 注意：仓库中的 factory_map.* 并非最初验收的那份（验收后又被重存过一次，帧已变）。
# 本对齐由 factory_slam/make_nav_map.py 对当前 factory_map.pgm 重新拟合
# （投影峰角度搜索 + 模板打分 + chamfer 校验，fit 记录见 maps/factory_map_nav_fit.json）。
MAP_ALIGN_THETA_DEG = 11.0
ROOM_CENTER_IN_MAP = (3.179, 0.665)

# ---- 地图文件 ----
# 导航/训练统一使用真值整备版地图（由 make_nav_map.py 生成，帧与 factory_map 一致）。
MAP_STEM = "factory_slam/maps/factory_map_nav"   # .pgm/.yaml（仓库相对路径）

# ---- 机器人 ----
# ROBOT_RADIUS 是导航/训练统一使用的安全圆半径：2D 训练环境的碰撞判定与落点间隙、
# 代价地图 footprint、评测碰撞判据都读它。它比车体真实外接圆（0.1525）小，
# 改动会改变训练环境语义（需重训），因此不随实测尺寸调整。
ROBOT_RADIUS = 0.12           # JetBot 机身半径（安全外接圆）
V_MAX = 0.3                   # m/s 前进上限

# ---- 车体实测几何（2026-10-11 从 factory_slam_2_odomfix.usd 直读）----
# 取数方法：左右轮关节 localPos0 + 车轮网格顶点实测（顶点法可绕开轮子姿态
# 对包围盒的干扰；AABB 直读会误判成左右轮不等大，实测两轮网格完全相同：
# 36925 个顶点、本地尺寸一致）。controller 侧失配（wheelDistance 0.1125 /
# wheelRadius 0.03）已由派生场景 factory_slam_2_odomfix.usd 修正。
WHEEL_TRACK = 0.0934          # 轮距：左右轮关节 localPos0 = ±0.0466995 => 0.0934 m
WHEEL_RADIUS = 0.0337         # 轮半径：网格顶点实测直径 0.0673 m => 半径 0.0337 m
BODY_LENGTH = 0.1744          # 车体外接盒 长（x，含天线/激光塔）
BODY_WIDTH = 0.1502           # 车体外接盒 宽（y，含两侧车轮）
BODY_FOOTPRINT_X = (-0.1302, 0.0442)   # base_link 系 x 范围；几何中心比原点靠后 4.3cm
BODY_FOOTPRINT_Y = (-0.0708, 0.0795)   # base_link 系 y 范围
BODY_CIRCUMSCRIBED_R = 0.1525          # 以 base_link 原点为圆心的真实外接圆半径
# ---- 倒车开关（2026-10-11）----
# 默认关闭 => 动作空间 v ∈ [0, V_MAX]，与静态阶段训练出的全部权重兼容。
# 一键打开：JETBOT_ALLOW_REVERSE=1（训练/部署/评测会同时生效，
# 因为 action_space、动作 clip、policy_runner 都读这一个常量）。
ALLOW_REVERSE = os.environ.get('JETBOT_ALLOW_REVERSE', '0') == '1'
V_BACK = 0.15 if ALLOW_REVERSE else 0.0   # m/s 倒车上限（0 = 不允许倒车）
W_MAX = 1.5                   # rad/s

# ---- 激光 ----
SCAN_BEAMS = 360
SCAN_MIN = 0.05
SCAN_MAX = 12.0               # 工厂链路量程（pointcloud_to_laserscan_factory.yaml）
SCAN_RATE = 10.0              # Hz（scan_time=0.1）

# ---- RL 观测维度 ----
OBS_DIM = SCAN_BEAMS + 5      # 360 scan + (rho, sin, cos) + (v, w) = 365，构建逻辑见 atomlib/obs.py

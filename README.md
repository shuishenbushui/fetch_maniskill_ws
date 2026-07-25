# Fetch ManiSkill 仿真环境（对接 robot_agent_ws）

在 **ManiSkill 3 / SAPIEN** 中加载内置 **Fetch**，默认场景为 **ReplicaCAD 公寓**，提供：

- Tk 控制面板（底盘 / 升降 / 6 轴臂 / 夹爪 / 概览相机）
- ROS 2 双向桥：话题名与 [`robot_agent_ws`](../robot_agent_ws/) / arm_robot `SimRosBridge` **一致**，Agent 无需改配置即可打通
- HTTP curl 接口：重置环境、仅重置机器人位姿（默认端口 `8766`）

> 本仓库是纯 Python 仿真工具链，**不是** Gazebo 包。物理后端固定 `physx_cpu`。

## 文件说明

| 路径 | 作用 |
|------|------|
| `environment.yml` | conda 环境定义（名称 `fetch_maniskill`） |
| `maniskill_sim/control_gui.py` | 主入口：Tk GUI + ROS 桥 + HTTP reset |
| `maniskill_sim/fetch_gui_env.py` | `ReplicaCADFetchGUI-v0`：单路可环绕概览相机 |
| `maniskill_sim/sim_ros_bridge.py` | ROS 2 话题桥（节点 `fetch_maniskill_sim_bridge`） |
| `maniskill_sim/fetch_mapping.py` | Agent 6DOF / lift / gripper ↔ Fetch 内部量映射；官方 rest 按关节名施加 |
| `maniskill_sim/demo.py` | 无 GUI 冒烟脚本 |
| `maniskill_sim/config/topics_config_sim.yaml` | 话题名一览（与 Agent 默认配置对齐） |

## Conda 环境

环境名：**`fetch_maniskill`**（与本机已有 ManiSkill 环境同名时可直接复用）。

系统依赖（GUI）：

```bash
sudo apt install python3-tk
```

### 方式 A：environment.yml

```bash
cd ~/Projects/yunji_ws/fetch_maniskill_ws
conda env create -f environment.yml          # 若已有同名环境则跳过
conda activate fetch_maniskill
```

### 方式 B：手动创建

```bash
conda create -n fetch_maniskill python=3.10 -y
conda activate fetch_maniskill
pip install mani-skill==3.0.1 torch opencv-python pillow scipy gymnasium
```

GPU 渲染需要可用的 NVIDIA 驱动 + Vulkan（`nvidia-smi` 正常）。无 GPU 时会自动回落软件 Vulkan（很慢）。

## 安装步骤

### 1. 激活 conda

```bash
conda activate fetch_maniskill
```

### 2. 下载 ReplicaCAD 公寓资产（约 1.6 GB，必需）

```bash
python -m mani_skill.utils.download_asset ReplicaCAD -y
```

若 HuggingFace 下载失败，可先处理代理，例如：

```bash
unset all_proxy ALL_PROXY
export https_proxy=http://127.0.0.1:7897 http_proxy=$https_proxy
python -m mani_skill.utils.download_asset ReplicaCAD -y
```

完成标志：`~/.maniskill/data/scene_datasets/replica_cad_dataset` 存在且约 1.6 GB。

### 3.（可选）ROS 2 + robot_drivers_msgs — 对接 Agent 时需要

- Ubuntu 22.04 + ROS 2 Humble
- 编译并 source 含 `robot_drivers_msgs` 的工作空间（例如本机 `robot_urdf_ws`）：

```bash
source /opt/ros/humble/setup.bash
source ~/Projects/yunji_ws/robot_urdf_ws/install/setup.bash
```

> 注意：先 source ROS，再 `conda activate`，再进仿真目录启动。未 source 时 GUI 仍可本地控制，但 ROS 桥为 `ok=False`。

## 使用方式

### 仅 GUI（可不 source ROS）

```bash
conda activate fetch_maniskill
cd ~/Projects/yunji_ws/fetch_maniskill_ws/maniskill_sim
python control_gui.py
```

常用参数：

```bash
python control_gui.py --build-config 3          # 不同公寓布局
python control_gui.py --shader minimal          # 更快渲染
python control_gui.py --scale 0.8               # 缩小窗口
python control_gui.py --http-port 8767          # 换 HTTP 端口
python control_gui.py --http-port 0             # 关闭 HTTP
```

### 带 ROS 桥（对接 robot_agent_ws）

```bash
source /opt/ros/humble/setup.bash
source ~/Projects/yunji_ws/robot_urdf_ws/install/setup.bash
conda activate fetch_maniskill
cd ~/Projects/yunji_ws/fetch_maniskill_ws/maniskill_sim
python control_gui.py --data-collection
```

`--data-collection` / `--teleop`：勾选跟随 ROS 指令，并按步发布状态与相机话题。

另开终端启动 Agent（默认 [`configs/default.yaml`](../robot_agent_ws/configs/default.yaml) **无需修改话题**）：

```bash
cd ~/Projects/yunji_ws/robot_agent_ws
# 按该仓库 README 激活其 conda / 启动方式
```

可用 primitives：`set_arm_joints`、`set_lift_height`、`set_gripper`、`move_base_velocity` 等。

### 冒烟 demo

```bash
conda activate fetch_maniskill
cd ~/Projects/yunji_ws/fetch_maniskill_ws/maniskill_sim
python demo.py                  # 写出 frames/
python demo.py --viewer
python demo.py --resets 3 --steps 120
```

### HTTP 重置（GUI 运行中）

默认监听 `0.0.0.0:8766`：

```bash
# 重置环境（env.reset）+ 机器人回 rest
curl -X POST http://127.0.0.1:8766/reset
curl 'http://127.0.0.1:8766/reset?seed=3'
curl -X POST http://127.0.0.1:8766/reset \
  -H 'Content-Type: application/json' -d '{"seed":3}'

# 仅重置机器人位姿（不 env.reset）
curl -X POST http://127.0.0.1:8766/reset_robot

# 状态
curl http://127.0.0.1:8766/status
```

| 方法 | 路径 | 行为 |
|------|------|------|
| POST/GET | `/reset`、`/sim/reset` | `env.reset(seed=...)` + UI 同步 rest |
| POST/GET | `/reset_robot`、`/sim/reset_robot` | 传送回 rest qpos + 初始 spawn，不重置场景 |
| GET | `/`、`/status`、`/health` | 运行状态 |

> 与 arm_robot 的 `sim_ws/maniskill_sim` **不要同时占用 8766**；可改 `--http-port`。

## ROS 话题（与 arm_robot / Agent 一致）

### 仿真发布（→ Agent）

| Topic | Type | 说明 |
|-------|------|------|
| `/robot/hardware_status/arm_joint_angles` | `sensor_msgs/JointState` | J1..J6，**度** |
| `/robot/hardware_status/head` | `sensor_msgs/JointState` | `head_pan`, `head_tilt`，**度** |
| `/robot/hardware_status/gripper` | `GripperStatus` | 0=闭 .. 1=开 |
| `/robot/hardware_status/lift` | `LiftStatus` | `current_height_mm` ∈ [385, 780] |
| `/robot/hardware_status/chassis_status` | `ChassisStatus` | JSON move_status |
| `/robot/hardware_status/chassis_connected` | `Bool` | 桥可用时为 true |
| `/camera/camera/color/image_raw` | `Image` | **头部** `fetch_head` |
| `/camera_ee/color/image_raw` | `Image` | **手腕/EE** `fetch_hand` |

### 仿真订阅（← Agent）

| Topic | Type | 说明 |
|-------|------|------|
| `/robot/arm_joint_command` | `Float64MultiArray` | `data[0:6]` 度 |
| `/robot/head_command` | `Float64MultiArray` | `data[0]=pan_deg`, `data[1]=tilt_deg` |
| `/robot/gripper_command` | `Float64MultiArray` | `data[0]` 0..1 |
| `/robot/lift_command` | `Int32` | `≥100` → `hw_mm=data-100` |
| `/robot/arm_stop_command` | `Empty` | 底盘速度清零 |
| `/cmd_vel` | `Twist` | `linear.x` + `angular.z` |

升降编解码（`lift_encoding: sim_bridge`）：

```text
hw_mm = clamp(travel_m * 1000 + 380, 385, 780)
command Int32 = 100 + hw_mm
travel_m = (hw_mm - 380) / 1000   # 映射到 Fetch torso_lift_joint
```

## 官方 Fetch 初始姿态与相机

来源：[ManiSkill Fetch](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/agents/robots/fetch/fetch.py)。

**1. `Fetch.keyframes["rest"]`（fetch.py 字面量）**

```text
[0, 0, 0, 0.386, 0, -0.370, 0.562, -1.032, 0.695, 0.955, -0.1, 2.077, 0, 0.015, 0.015]
```

其中 `wrist_flex≈2.077 rad (~119°)`，臂会显得很“拧”；且该数组与 SAPIEN `active_joints` 顺序不一致，ReplicaCAD 里直接 `agent.reset(rest.qpos)` 还会错位。**看起来怪是官方 keyframe 本身的问题，不是 GUI 滑条默认值乱设。**

**2. 本仓库默认起始姿（推荐）**

与 ManiSkill `TableSceneBuilder` 给 Fetch 的 ready 姿相同（按 active_joints 写死）：躯干升起、头朝前、臂收起待命：

```text
torso=0.386, head_pan=0, head_tilt=0
arm: [0, -π/4, 0, π/4, 0, π/3, 0], grip≈0.015
spawn (ReplicaCAD): [-1, 0, 0.02]
```

**头部云台**

- GUI：`head_pan` / `head_tilt` 滑条（rad）
- ROS（与臂相同，线单位为**度**）：
  - 命令：`/robot/head_command` → `Float64MultiArray` `[pan_deg, tilt_deg]`
  - 状态：`/robot/hardware_status/head` → `JointState` `name=[head_pan,head_tilt]`，`position` 为度
  - 限位：pan ∈ [-1.57, 1.57] rad，tilt ∈ [-0.76, 1.45] rad（官方 URDF）
- `robot_agent_ws` 目前尚未封装 head primitive；可用 `ros2 topic pub` 直接测仿真。

机载相机沿用官方 `CameraConfig`（**勿改**）：

| 相机 | uid | 分辨率 | fov | 挂载 |
|------|-----|--------|-----|------|
| 头 | `fetch_head` | **128×128** | 2 | `head_camera_link` |
| 腕 | `fetch_hand` | **128×128** | 2 | `gripper_link` |

GUI 概览使用 `ReplicaCADFetchGUI-v0` 的**单路**自由 `render_camera`（以机器人为中心，VIEW 滑条控制）。

## 6DOF Agent ↔ Fetch 映射

`robot_agent_ws` 硬编码 **6 轴臂**；Fetch 有 **7 轴臂 + torso + head**：

| Agent / ROS | Fetch |
|-------------|-------|
| J1..J6 | `shoulder_pan` … `wrist_flex` |
| （无） | `wrist_roll` 固定为 rest |
| lift travel | `torso_lift_joint`（约 0..0.386 m） |
| gripper 0..1 | 双指 mimic 开合 |
| head 相机 | `fetch_head` → `/camera/camera/...` |
| wrist / EE 相机 | `fetch_hand` → `/camera_ee/...` |

> 注意：`robot_agent_ws` 默认把 `head_image_topic` 指到 `/camera_ee`（与真机 EE 命名相反）。对接本 Fetch 仿真时请在 Agent 配置里改为：
> `head_image_topic: /camera/camera/color/image_raw`，`wrist_image_topic: /camera_ee/color/image_raw`。

Agent 默认 `arm_init_deg` 是 Realman 收纳角，打到 Fetch 上姿态会不同，但**话题契约兼容**。

## 常见问题

1. **ROS 未连接**  
   启动前未 source Humble / `robot_drivers_msgs`。GUI 仍可用滑条；桥显示 `ok=False`。

2. **夹爪/升降状态不发布**  
   缺少 `robot_drivers_msgs`。请 source 含该包的 `install/setup.bash`。

3. **启动报缺 ReplicaCAD**  
   执行 `python -m mani_skill.utils.download_asset ReplicaCAD -y`。

4. **端口占用 / Address already in use**  
   另一路仿真（如 `sim_ws`）占了 8766。用 `--http-port 8767` 或先停掉另一进程。

5. **画面很卡**  
   无 NVIDIA Vulkan 时走软件渲染。可试 `--shader minimal`。

## 联调检查清单

1. `python control_gui.py` → 公寓 + Fetch + 滑条可动  
2. `python control_gui.py --data-collection`（已 source ROS）→ `ros2 topic list` 出现 `/robot/*` 与两路相机  
3. 启动 `robot_agent_ws` → 臂/升降/夹爪/底盘指令生效，能读状态与图像  
4. `curl /reset` 后场景与机器人复位；`curl /reset_robot` 只复位机器人

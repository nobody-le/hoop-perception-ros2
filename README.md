# Hoop Perception ROS 2

基于 ROS 2 Jazzy + Orbbec Astra S 的实时篮筐检测与三维定位实验工程。

- 实时检测画面：<http://localhost:8082/>（1×TTA，GPU 可用时自动用 GPU）
- v1 三维页面：<http://localhost:8083/>（默认版本）
- v2 实验页面：<http://localhost:8084/>（RANSAC 椭圆 + 深度融合，默认不自启）
- 标准输出：`/perception/hoop_target`（v1）和 `/perception/hoop_target_v2`（v2）

> `base_link` 在本工程中定义为**相机安装座**：节点发布静态
> `base_link -> astra_s_link`（identity）。真实机器人部署时替换为实测外参。
>
> v1 是当前推荐版本；v2 是实验分支，中心位置与 v1 基本一致，主要增量是
> 椭圆法向和深度来源，代价是延迟更高。

---

## 1. 目录结构

```text
hoop-perception-ros2/
├── README.md
├── models/hoop.onnx                 # 冻结的 v3neg 检测模型
├── src/
│   ├── hoop_interfaces/             # HoopTarget.msg
│   ├── hoop_yolo/                   # 检测器、几何、数据采集、训练脚本
│   ├── hoop_depth_tools/            # 深度探针/质量工具
│   └── ros2_astra_camera/           # vendored Orbbec 驱动（上游 f7e71d9）
├── demo/
│   ├── hoop_target_demo.py          # v1：bbox + 已知圈径
│   ├── hoop_target_v2.py            # v2：RANSAC 椭圆 + 深度融合
│   ├── hoop_live_fast.py            # 8082 MJPEG 检测页
│   ├── hoop_dashboard.py            # 8083 v1 页面
│   └── hoop_dashboard_v2.py         # 8084 v2 页面
├── deploy/                          # 可移植 runner / systemd 安装
├── scripts/                         # 一键启动、停止、录包、回放、采数据
├── tools/annotate_video.py          # 手机视频离线标注
├── systemd/                         # 服务模板
└── bags/ logs/                      # 运行时输出（gitignore）
```

---

## 2. 环境与依赖

- Ubuntu 24.04 / WSL2，ROS 2 Jazzy
- Orbbec Astra S（USB 2.0）
- Python 3.12；`numpy`、`opencv-python`、`onnxruntime`
- 可选：CUDA 版 `onnxruntime-gpu` + 与 CUDA 匹配的 PyTorch 环境，用于 1×TTA 实时推理
- `ffmpeg`（离线视频编码）
- WSL 下使用 `usbipd-win` 把相机挂进 WSL

安装依赖：

```bash
sudo apt install ros-jazzy-image-geometry ros-jazzy-camera-info-manager \
  ros-jazzy-image-transport ros-jazzy-image-publisher \
  libgflags-dev libgoogle-glog-dev libusb-1.0-0-dev libeigen3-dev ffmpeg

# Python 推理依赖（系统 Python）
python3 -m pip install --user --break-system-packages --no-deps onnxruntime==1.19.2
```

> vendored `ros2_astra_camera` 来自
> <https://github.com/orbbec/ros2_astra_camera>（commit `f7e71d9`），
> 用于避免驱动版本漂移；其许可证以原仓库为准。

---

## 3. 一键启动（实时）

```bash
cd ~/projects/hoop-perception-ros2

# 首次：构建 ROS 2 工作区
./scripts/build.sh

# 启动相机 + 8082 快速画面 + v1 目标 + 8083 页面
./scripts/start_live.sh
```

打开 <http://localhost:8083/>。

脚本行为：

1. 若工作区未构建，先执行 `scripts/build.sh`；
2. 若没有 `astra_camera_node`，通过 `deploy/run_hoop_camera.sh` 启动相机
   （WSL 下会自动尝试 `usbipd attach`，默认 busid `5-2`）；
3. 启动 8082、v1 target、8083 dashboard，PID 写入 `logs/`；
4. 若 8082/8083 已被占用会直接报错，不会和已安装的 systemd demo 混跑。

停止：

```bash
./scripts/stop_live.sh
```

### 可选：v2 实验页面

```bash
./scripts/start_v2.sh     # 需要 v1 正在运行；打开 http://localhost:8084/
./scripts/stop_v2.sh
```

### 可选：systemd 开机自启

```bash
./deploy/install_systemd.sh
sudo systemctl start hoop-camera hoop-fast hoop-target hoop-dashboard
```

安装脚本只 enable v1 四个服务；v2 单元安装但不 enable，避免实验版本覆盖默认版本。

### Python / GPU 选择

`deploy/env.sh` 的查找顺序：

1. 环境变量 `HOOP_PY`；
2. `~/venvs/hoop/bin/python`（若存在）；
3. 系统 `python3`。

若使用 CUDA，venv 中需要 `onnxruntime-gpu`，并且 `HOOP_PY` 指向该 venv。
脚本会自动把 `~/venvs/hoop/lib/python3.12/site-packages/nvidia` 加入
`LD_LIBRARY_PATH`。

---

## 4. 回放方式

### 4.1 ROS bag 回放

录包（相机 + 目标 + TF）：

```bash
./scripts/record_bag.sh
# 或指定输出：./scripts/record_bag.sh /path/to/bag
```

回放（先停止相机）：

```bash
./scripts/replay_bag.sh /path/to/bag
```

`replay_bag.sh` 会启动 8082 快速画面、v1 target、8083 dashboard，然后
`ros2 bag play --clock`。bag 至少应包含：

```text
/astra_s/color/image_raw
/astra_s/color/camera_info
/tf
/tf_static
```

v2 回放还需要 `/astra_s/depth/image_raw` 和 `/astra_s/depth/camera_info`。
如果 bag 里没有 `astra_s_link -> astra_s_color_optical_frame`，v1 会因 TF 缺失
发布 `INVALID`；此时重新录一段包含 `/tf`、`/tf_static` 的 bag。

### 4.2 手机视频离线回放

手机视频通常是 HLG HDR；直接解码会发灰，模型得分接近噪声。工具默认用
`gamma 2.2` 做曝光归一化：

```bash
python3 tools/annotate_video.py input.mp4 annotated.mp4 --gamma 2.2
```

输出：

- `annotated.mp4`：带框视频，保留原音轨
- `annotated.mp4.json`：帧数、有框帧比例、平均置信度等
- `annotated.mp4.ffmpeg.log`

SDR 视频用 `--gamma 1.0`。该工具使用 4×TTA + 时序 3/8 + 显示端宽高比过滤，
与离线实验一致。

---

## 5. 数据获取方式

### 5.1 实时数据

相机话题：

```text
/astra_s/color/image_raw
/astra_s/color/camera_info
/astra_s/depth/image_raw
/astra_s/depth/camera_info
/tf  /tf_static
```

录包命令见 `scripts/record_bag.sh`。

### 5.2 训练集采集

```bash
./scripts/start_live.sh
./scripts/capture_dataset.sh ~/hoop_dataset
```

或直接：

```bash
ros2 run hoop_yolo hoop_capture --ros-args \
  -p output_dir:=$HOME/hoop_dataset -p period_sec:=1.0
```

采集后按 `hoop_yolo/README.md`：

1. 用 CVAT 标注一类 `hoop`，框紧贴篮圈（不含网/背板）；
2. `python3 src/hoop_yolo/scripts/split_dataset.py --root ~/hoop_dataset`；
3. 训练/导出：

```bash
source ~/venvs/hoop/bin/activate
python src/hoop_yolo/train/train.py \
  --data src/hoop_yolo/train/hoop.yaml --weights yolov8n.pt \
  --epochs 100 --batch 8 --device 0
python src/hoop_yolo/train/export_onnx.py \
  --weights runs/hoop/yolov8n/weights/best.pt \
  --out models/hoop.onnx
```

数据集和训练视频不随仓库提交；`models/hoop.onnx` 已包含，可直接跑推理。

---

## 6. 方案取舍

| 方案 | 做法 | 优点 | 代价 |
|---|---|---|---|
| **v1（默认）** | YOLO bbox 中心 + bbox 宽度 + 已知圈径 0.47 m | 简单、稳定、延迟低（~20–50 ms）、不依赖深度 | 圆心是 bbox 中心；法向固定竖直；单目尺度受 bbox 抖动影响 |
| **v2（实验）** | RANSAC 椭圆 + 已知圈径 + 深度门控融合 | 有椭圆法向、深度来源，debug 更完整 | RANSAC 候选评分开销大（页面 stamp age 约 250 ms）；深度只在背板/周边有效；轮廓椭圆仍是外圈近似 |
| **快速画面 8082** | 1×TTA + GPU（可用时） | 12–17 fps，快速移动更连续 | 1×TTA 对极端姿态的鲁棒性不如 4×TTA |
| **标准画面（未启用）** | 4×TTA + CPU | 框更稳、更紧 | 约 7.5 fps，快速移动容易丢帧 |
| **320×240@30** | 降分辨率换帧率 | 29 fps | 当前模型 **0 检出**（篮圈太小），不可用 |
| **原始深度** | 直接用深度测距 | 直接公制 | 篮圈细/深色，深度基本无效；只有 7% 左右像素有效 |

关键取舍：

- **深度不直接测篮圈**：Astra S 在 1.9 m 处对细黑圈基本无回波；有效点集中在背板右侧和地面。
- **v2 的深度是“背板/周边约束”**，不是篮圈表面的直接深度；因此用 `rim_depth_offset_m=0.03` 做圈面偏移，再 70% 深度 + 30% 椭圆位姿融合。
- **手机视频优于现场相机**的主要原因是输入差异：手机 1080p30，Astra S 640×480 约 14–17 fps；不是模型本身在离线时突然变强。
- **短时预测已从 v1 移除**；当前 v1 无预测，检测丢失即 `LOST`。

---

## 7. 测量依据

### 7.1 三维几何

相机内参（Astra S 彩色，实测）：

```text
fx = fy = 570.3422 px
cx = 319.5, cy = 239.5
image 640 x 480
```

已知篮圈内径：

```text
D = 0.47 m
```

v1 深度：

```text
z = fx * D / bbox_width_px
x = (u - cx) * z / fx
y = (v - cy) * z / fy
```

v2 椭圆尺度使用椭圆长轴 `major`：

```text
z_pose = fx * D / major_px
```

再经 TF 从 `astra_s_color_optical_frame` 变到 `base_link`。

### 7.2 坐标与时间

- `base_link` = 相机安装座；`base_link -> astra_s_link` 为静态 identity。
- `HoopTarget.header.stamp` = 图像曝光时间（来自图像 header），不是发布时刻。
- 静态相机使用最新 TF；真实运动载体必须改为按图像 stamp 查 TF。
- `HoopTarget.header.frame_id = base_link`。
- 状态：`TRACKING / DEGRADED / LOST / INVALID / OUT_OF_FOV`。

### 7.3 深度-彩色配准

驱动开启 `depth_registration:=true` 后：

- 深度图 `frame_id` 是 `astra_s_color_optical_frame`，说明已对齐到彩色；
- 但 `/astra_s/depth/camera_info` 的 `K` 全是 `NaN`（驱动问题）；
- 因此 v2 **不使用 depth K，直接用彩色 K**；
- 深度整体有效率约 7.1–7.6%；
- 篮圈 bbox 内约 700–800 个有效点（背板右侧），篮圈环上基本为 0；
- v2 在 bbox 外扩 30% 区域取有效深度中值，缓存 0.5 s，`|z_depth - z_pose| < 0.20 m` 才融合；
- 融合后 `source=YOLO_DEPTH`，否则 `YOLO_MONO`。

### 7.4 v2 RANSAC 椭圆

- 以 YOLO bbox 为先验，生成 600 个候选椭圆（中心、长短轴、±6° 滚转）；
- 在 bbox 区域计算 Canny 水平边缘的距离变换；
- 对候选椭圆采样 48 点，统计篮圈条带内距离 < 2 px 的内点数 + 覆盖率；
- 对长轴偏离 bbox、中心偏移加惩罚；
- 最优椭圆做 0.4 当前 + 0.6 历史的平滑；
- 失败回退 bbox 椭圆；当前场景 debug 通常显示 `ellipse=ransac`。

### 7.5 指标口径

- 有框帧：该帧至少一个经过时序确认的框；
- 平均置信度：有框帧的最大确认框分数均值；
- 3D 误差：本仓库尚未接入动捕/全站仪真值，不能给出验收级 RMSE；
- 页面 `stamp age` 是“当前时间 − 图像曝光时间”，包含采集、推理、排队；
- 置信度和协方差是启发式值，不是标定后的统计量。

---

## 8. 实验结论

### 8.1 手机视频离线

| 视频 | 分辨率 / 帧数 | 有框帧 | 平均置信度 | 最高 | 主要问题 |
|---|---|---|---|---|---|
| `VID_20261205_123207` | 1920×1080 / 499 | **95.39%** | 0.403 | 0.653 | 电视边缘极端竖框误检（显示端过滤） |
| `VID_20261203_221506` | 1080×1920 / 636 | **75.79%** | 0.441 | 0.650 | 15–21 s 贴近画面边缘/逆光时漏检，最长 1.13 s |

- 原始 HLG 直读：抽样帧最高分约 **0.0008**，0 检出；
- `gamma 2.2` 后恢复到上表结果，说明手机视频的主要问题是 HDR 曝光，不是模型完全失效。

### 8.2 现场相机

- 640×480 彩色约 **14–17 fps**；320×240 可到 **29 fps**，但当前模型 0 检出；
- 快速画面 1×TTA 约 **12–17 fps**；标准 4×TTA CPU 约 **7.5 fps**；
- v1 当前示例：`bbox 139×61px → z=1.93 m`，中心约 `(1.93, −0.06, 0.28)`，`YOLO_MONO`；
- v2 当前示例：`ellipse=ransac 143/23 → z_pose=1.91 m`，深度 `1.96 m → 1.93 m`，`diff≈+0.05 m`，中心 `(1.925, −0.055, 0.274)`，`YOLO_DEPTH`；
- v2 与 v1 中心差约 **1 cm**；v2 的增量主要是法向和深度来源，不是中心精度大幅提升。

### 8.3 结论

1. 当前场景优先用 **v1**：简单、延迟低、中心稳定；v2 保留作对比。
2. 想接近手机视频的快速运动表现，最大瓶颈是 **相机 640×480@14–17 fps**，不是后处理。
3. 深度-彩色配准已修正到“可用深度中值”的级别，但篮圈本身仍无深度；v2 的深度是背板约束。
4. 当前是演示/实验工程，不是验收级精度系统；验收级需要真值链、标定和更好的传感器/分割模型。

---

## 9. 验证与复现

- 模型 SHA256：`b406e7217c55952a3c127d93fff5a79495d29f79b721219f54688fe626ba8265`
- 查看目标：

```bash
ros2 topic echo /perception/hoop_target
ros2 topic echo /perception/hoop_target_v2
```

- 页面：8082/8083/8084（见上）。
- 运行测试：

```bash
colcon test --packages-select hoop_yolo hoop_depth_tools
colcon test-result --verbose
```

---

## 10. 已知限制

- `base_link` 是相机安装座，不是机器人基座；需要填入真实外参。
- v1 的圆心是检测框中心，不是内圈圆心；z 来自 bbox 宽度，受检测框抖动影响。
- v2 的 RANSAC 椭圆多数情况下拟合的是篮圈外沿/横条，不是内圈孔；深度只来自背板周边。
- 深度相机 `camera_info.K` 为 NaN，使用彩色 K 是当前驱动的 workaround。
- 手机 HLG 视频必须做 gamma/tonemap，否则模型几乎无响应。
- 仓库不含数据集、训练视频和现场 bag；只包含模型和代码。
- 快速画面默认 1×TTA；极端姿态下可能不如 4×TTA。

---

## 11. 第三方与许可

- `src/ros2_astra_camera` 为 Orbbec 上游驱动的 vendored 副本，许可证以原仓库为准。
- 其余代码为本实验工程代码；对外发布前请按实验室要求补充 LICENSE。

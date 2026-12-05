# hoop_depth_tools

Astra S 深度相机的最小可用工具链：

- `depth_probe`：给一个像素/ROI，输出 `base_link` 下的 3D 点，用来验证驱动、内参、单位、tf 和时间戳。
- `depth_quality`：对平面板采 N 帧，输出中位深度、平面 RMS、法向角、无效比例，并写 CSV。
- `scripts/astra_healthcheck.sh`：一次检查 USB、话题、帧率、camera_info、tf。
- `scripts/setup_host.sh`：安装 Orbbec 驱动依赖和 udev 规则。

> Astra S 深度量程是 **0.4–2.0 m**。3 m 外没有深度，不属于本包；那部分用 OV7251 单目 + 已知圈径。

---

## 1. WSL 里接 USB

Windows 管理员 PowerShell：

```powershell
usbipd list
usbipd bind --busid 5-2        # 只需一次；busid 以实际为准
usbipd attach --wsl --busid 5-2
```

WSL 里确认：

```bash
lsusb | grep -i 2bc5
# 期望：2bc5:0402 ... ASTRA S
```

WSL 重启或拔插后要重新 `attach`。

---

## 2. 一次性安装依赖

```bash
sudo bash ~/ros2_ws/src/hoop_depth_tools/scripts/setup_host.sh
```

脚本会安装：

- `libgflags-dev`、`libgoogle-glog-dev`、`libuvc-dev`
- `ros-jazzy-image-publisher`
- `ros-jazzy-camera-calibration`
- Orbbec 的 `56-orbbec-usb.rules`

装完重新登录一次（脚本会把你加入 `dialout`，为后面 IMU 串口用），再重新 attach 相机。

---

## 3. 编译

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
colcon build --symlink-install --packages-up-to astra_camera hoop_depth_tools \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

如果 `astra_camera` 编译失败，先看缺的是不是 `libuvc`/`glog`/`image_publisher`；这些由 `setup_host.sh` 安装。

---

## 4. 启动 Astra S

先关 IR 和点云，保带宽和稳定：

```bash
ros2 launch astra_camera astra.launch.xml \
  camera_name:=astra_s \
  enable_ir:=false \
  enable_point_cloud:=false
```

确认话题：

```bash
ros2 topic list | grep astra_s
ros2 topic hz /astra_s/depth/image_raw
ros2 topic hz /astra_s/color/image_raw
ros2 topic echo /astra_s/depth/camera_info --once --field header.frame_id
```

期望帧 ID：`astra_s_depth_optical_frame`。驱动还会发布 `astra_s_link`、`astra_s_color_optical_frame` 和对应 tf。

台架上补一条 `base_link -> astra_s_link`：

```bash
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --frame-id base_link --child-frame-id astra_s_link
```

装到机器人后，这条换成 URDF 里的真实外参。

---

## 5. 用 depth_probe 验证整条链

```bash
ros2 run hoop_depth_tools depth_probe
```

另开终端，给一个 21×21 的 ROI：

```bash
ros2 topic pub --once /depth_probe/roi \
  sensor_msgs/msg/RegionOfInterest \
  "{x_offset: 310, y_offset: 230, width: 21, height: 21}"
```

读取结果：

```bash
ros2 topic echo /depth_probe/point --once
ros2 topic echo /depth_probe/valid --once
```

也可以按像素：

```bash
ros2 topic pub --once /depth_probe/pixel \
  geometry_msgs/msg/PointStamped \
  "{point: {x: 320.0, y: 240.0, z: 0.0}}"
```

**判据**：1 m 处正对平面板，`point.z` 约 1.0，`x/y` 约 0；`valid: true`。无效深度会发布 NaN，同时 `valid: false`。

话题/帧名不一致时用参数覆盖：

```bash
ros2 run hoop_depth_tools depth_probe --ros-args \
  -p depth_topic:=/astra_s/depth/image_raw \
  -p camera_info_topic:=/astra_s/depth/camera_info \
  -p target_frame:=base_link
```

---

## 6. 深度质量测试

把平面板放在卷尺量好的距离上，板面尽量正对相机，ROI 落在板中央：

```bash
ros2 run hoop_depth_tools depth_quality --ros-args \
  -p frames:=30 \
  -p roi_x:=220 -p roi_y:=140 -p roi_width:=200 -p roi_height:=200 \
  -p output_csv:=/tmp/dq_1m.csv
```

输出示例：

```text
summary {"frames": 30, "median_m_mean": 1.0002, "median_m_std": 0.0011,
         "plane_rms_m_mean": 0.0032, "valid_ratio_mean": 0.998}
```

建议测 0.5 / 1.0 / 1.5 / 2.0 m 四档，每档 30 帧，记录：

| 指标 | 含义 | 建议目标 |
|---|---|---|
| `median_m_mean` | 与卷尺的偏差 | 1 m ≤10 mm，2 m ≤20 mm |
| `median_m_std` | 静态重复性 | ≤3 mm |
| `plane_rms_m_mean` | 平面度/噪声 | 1 m ≤5 mm |
| `valid_ratio_mean` | 有效率 | 哑光板 ≥0.95 |

黑色、镜面、橙色金属篮圈会显著掉点，单独记录，不要混进“白墙”指标。

---

## 7. 标定流程

### 7.1 彩色内参

```bash
ros2 run camera_calibration cameracalibrator \
  --size 8x6 --square 0.03 \
  image:=/astra_s/color/image_raw camera:=/astra_s/color
```

- 30–50 组，覆盖四角、远近、倾斜；RMS <0.3 px。
- 保存 `ost.yaml`，启动时用 `color_info_url:=file:///绝对路径/ost.yaml` 加载。

### 7.2 深度内参

- 优先用驱动/出厂的 `camera_info`，不要自己标 IR，除非能关投影并加 IR 补光。
- 用 `depth_quality` 在 1 m/2 m 平面验证；超差再考虑重标或降级。

### 7.3 深度-彩色外参

- 简单路线：启动时加 `depth_registration:=true`，让驱动输出对齐到彩色的深度；代价是重采样。
- 精确路线：固定 `depth_registration:=false`，用棋盘格/ChArUco 标 `T_color_depth`；近距 ROI 用这个变换投影。
- 先用简单路线跑通，再决定是否换精确路线。

### 7.4 base_link

- 台架：`base_link -> astra_s_link` 用上面的静态 tf。
- 机器人：写进 URDF，用已知点复核，误差 <5 mm。

---

## 8. 一键体检

```bash
bash ~/ros2_ws/src/hoop_depth_tools/scripts/astra_healthcheck.sh
```

它会打印 USB、话题、10 s 帧率、`camera_info` 帧名、topic QoS 和 tf 树。

---

## 9. Jazzy 兼容补丁与台架注意

`ros2_astra_camera` 原始代码按旧版 ROS 2 写的，在 Jazzy 上做了最小补丁：

- `cv_bridge/cv_bridge.h` → `.hpp`
- `image_geometry/pinhole_camera_model.h` → `.hpp`
- `constants.h` 增加 `<cstdint>`
- `nlohmann/json.hpp` 改用仓库自带的 `astra_camera/json.hpp`
- `OnParametersSetCallbackType` → `OnSetParametersCallbackType`
- `camera_link_frame_id` 默认值改为 `camera_name + "_link"`，否则 tf 树会断在 `camera_link`

**tf 时间戳**：Astra 驱动输出的图像 stamp 可能比 `/tf` 新几十到几百毫秒，`depth_probe` 默认 `tf_use_latest_on_failure: true`，按最新 tf 变换。相机刚性固定在 `base_link` 上时这是正确的；如果相机装在云台/机械臂上，必须设为 `false`，否则会用错时刻的外参。

**实测帧率**：WSL + usbip 下 depth-only 约 13 Hz（640×480）。台架静态测试够用；上机器人做动态前，优先在原生 Ubuntu 或降低分辨率/帧率再测。

## 10. 常见问题

| 现象 | 先查 |
|---|---|
| `lsusb` 没有 `2bc5` | `usbipd list`；重新 attach；WSL 重启后要重接 |
| `Permission denied` 访问 USB | `setup_host.sh` 的 udev 规则没装；重插相机 |
| 驱动编译报 `libuvc`/`glog` | 重跑 `setup_host.sh` |
| 有彩色没深度 | 目标 <0.4 m 或 >2 m；`enable_depth`；USB 带宽 |
| 深度大面积 0 | 黑/镜面/强光；投影被遮挡；曝光 |
| 帧率低/掉线 | 关 IR/点云；彩色降到 7 fps；换 USB 控制器 |
| `tf failed` | 目标帧名；`base_link -> astra_s_link`；`view_frames` |
| `unsupported depth encoding` | `ros2 topic echo ... --field encoding`；工具支持 `16UC1`/`32FC1`/`mono16` |

---

## 10. 边界

- 深度只到 2 m；不要拿它做 3–5 m 篮筐测距。
- 结构光对阳光、黑色、镜面、强反光不稳定；实验室拉帘、哑光目标。
- USB 2.0；深度+彩色+IR+点云全开容易超带宽。
- 彩色是卷帘；运动载体上主检测用 OV7251 全局快门，Astra S 彩色只做先验。

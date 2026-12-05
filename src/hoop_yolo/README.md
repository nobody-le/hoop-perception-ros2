# hoop_yolo

YOLO + RGB-D hoop perception for the lab acceptance task.

**1–2 m, 10 mm target:** the precision comes from the known rim inner
diameter, not from raw Astra S depth. The image ellipse gives a
known-diameter circle pose; Astra S depth is only a sanity check/initialiser.
**3–5 m:** depth is invalid, so the same known-diameter pose is used without
depth.

## Why not raw depth

Measured Astra S depth bias in the lab was −12…+27 mm from 0.5–2.0 m.
Blending that into a 10 mm target would dominate the error. The known-diameter
conic pose was 3.9 mm at 1 m and 2.4 mm at 2 m in simulation with 0.2 px
ellipse noise. Real accuracy depends on the ellipse/label quality.

## Pipeline

```text
Astra S colour 640×480@30
  → YOLO ONNX bbox (class: hoop)
  → crop → orange mask / edge ellipse fit
  → known-diameter conic pose (centre + normal)
  → depth consistency check (1–2 m only; never blended)
  → tf to base_link at image stamp
  → /perception/hoop_target (HoopTarget)
```

If the ellipse fit fails but depth is valid, the node publishes a
`DEGRADED` bbox-centre + depth point. If no detection, `LOST`.

## Packages

- `hoop_interfaces` — `HoopTarget.msg`
- `hoop_yolo` — YOLO inference, ellipse pose, dataset capture
- Existing `hoop_depth_tools` — Astra S depth probe/quality

## 1. Collect data

Start Astra S (colour on, IR off, point cloud off):

```bash
ros2 launch astra_camera astra.launch.xml \
  camera_name:=astra_s enable_ir:=false enable_color:=true enable_point_cloud:=false
```

Capture synchronized colour/depth:

```bash
ros2 run hoop_yolo hoop_capture --ros-args \
  -p output_dir:=$HOME/hoop_dataset \
  -p period_sec:=1.0
```

Move the camera/hoop through:

- distances 0.5 / 1.0 / 1.5 / 2.0 m; if possible 3–5 m too;
- azimuth ±60°, camera roll/pitch;
- normal light, backlight, dim;
- partial occlusion, ball through, people walking;
- different backgrounds.

Aim for **300–500 labelled frames**, not 30 s of adjacent video frames.

## 2. Label

Use CVAT (already installed in this environment) or any YOLO labeler.

- One class: `hoop`.
- Bbox tightly around the **orange rim**, not the backboard/net.
- Do not include the net or the backboard unless they are part of the rim.
- If the rim is not orange, the node's colour mask will fail; switch to a
  segmentation/keypoint model later, or label the rim mask.
- Export **YOLO 1.1** format.

Expected flat layout before split:

```text
~/hoop_dataset/
  images/*.jpg
  labels/*.txt
  depth/*.png
```

Split:

```bash
python3 ~/projects/hoop-perception-ros2/src/hoop_yolo/scripts/split_dataset.py --root ~/hoop_dataset
```

This creates `images/train`, `images/val`, `labels/train`, `labels/val`.

## 3. Train and export

The inference node uses OpenCV DNN, so ROS 2 does **not** need PyTorch.
Training uses a separate venv:

```bash
bash ~/projects/hoop-perception-ros2/src/hoop_yolo/scripts/setup_train_env.sh
source ~/venvs/hoop/bin/activate
```

Edit `train/hoop.yaml` (`path`, `train`, `val`) if your dataset is elsewhere.

```bash
python ~/projects/hoop-perception-ros2/src/hoop_yolo/train/train.py \
  --data ~/projects/hoop-perception-ros2/src/hoop_yolo/train/hoop.yaml \
  --weights yolov8n.pt \
  --epochs 100 --batch 8 --device 0

python ~/projects/hoop-perception-ros2/src/hoop_yolo/train/export_onnx.py \
  --weights runs/hoop/yolov8n/weights/best.pt \
  --out ~/projects/hoop-perception-ros2/models/hoop.onnx
```

RTX 5060 needs CUDA 12.8+ wheels; the setup script installs cu128.

## 4. Run

The inference node uses system Python + ONNX Runtime (no torch).  Install the
runtime without letting pip upgrade the ROS NumPy:

```bash
python3 -m pip install --user --break-system-packages --no-deps "onnxruntime==1.19.2"
```

```bash
ros2 launch hoop_yolo hoop_yolo.launch.py \
  model_path:=$HOME/ros2_ws/models/hoop.onnx
```

Output:

```bash
ros2 topic echo /perception/hoop_target
```

`HoopTarget` fields:

- `header.stamp` — colour image exposure time
- `header.frame_id` — `base_link`
- `center` — rim inner-circle centre
- `normal` — rim plane normal
- `covariance` — row-major 3×3
- `status` — TRACKING / DEGRADED / LOST / INVALID
- `source` — YOLO_DEPTH (depth consistent), YOLO_MONO (known-D only),
  DEPTH_ONLY (bbox+depth fallback)

## 5. Validation

Do **not** use mAP as the acceptance metric. Use:

- 3D centre error vs tape/total station/mocap;
- normal error;
- timestamp error and end-to-end latency;
- status correctness under occlusion;
- availability at 1–2 m and 3–5 m.

Current software verification:

- `pytest` in `hoop_yolo`: 11 passed (circle pose 1/1.5/2/3/5 m, 0.2 px noise).
- `hoop_interfaces` + `hoop_yolo` build.
- Synthetic colour + fake detector: node publishes finite `HoopTarget`
  (`status=TRACKING`, `source=YOLO_MONO`).
- Real Astra S driver/depth verified separately.

Synthetic smoke test completed: 60 train / 15 val synthetic projected
circles, YOLOv8n 20 epochs, mAP50=1.0, exported ONNX (13 MB), ROS 2 node
published a finite `HoopTarget` through ORT. This validates the plumbing, not
real accuracy.

Not yet done: real labelled dataset, real 10 mm validation. That needs the
data collection/labelling step above.

## 6. Tuning

- `diameter_m`: measure the actual rim inner diameter; do not assume 450 mm.
- `orange_h_*`, `orange_s_min`, `orange_v_min`: tune on the real rim.
- `bbox_margin`: expand the YOLO box so the whole rim is inside.
- `conf_threshold`, `iou_threshold`: start 0.25/0.45.
- `tf_use_latest_on_failure`: true for a rigid mount; false on a gimbal.

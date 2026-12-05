"""Export a trained YOLO checkpoint to ONNX for the ROS 2 node.

Run inside the training venv:
  python train/export_onnx.py --weights runs/hoop/yolov8n/weights/best.pt
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default="~/ros2_ws/models/hoop.onnx")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    exported = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=12)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out)
    print(f"copied {exported} -> {out}")


if __name__ == "__main__":
    main()

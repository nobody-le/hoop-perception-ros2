"""Fine-tune a pretrained YOLO model on the lab hoop dataset.

Run inside the training venv:
  python train/train.py --data train/hoop.yaml --weights yolov8n.pt
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="train/hoop.yaml")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/hoop")
    parser.add_argument("--name", default="yolov8n")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=30,
        workers=4,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()

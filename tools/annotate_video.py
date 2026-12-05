#!/usr/bin/env python3
"""Offline phone-video test: 4x TTA + temporal confirmation + annotated MP4.

The live Astra S stream is SDR; phone videos are often HLG HDR.  The detector
needs gamma 2.2 on the phone frames, otherwise the raw decode is washed out and
the model returns noise-level scores.  The output frame is also gamma-normalised
so it looks natural on an SDR player.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src", "hoop_yolo"))
from hoop_yolo.yolo_detector import YoloOnnxDetector


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default=os.path.join(REPO, "models", "hoop.onnx"))
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--rotations", type=int, default=4)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--min-aspect", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        raise SystemExit("cannot open " + a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(total, a.limit) if a.limit else total
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot read " + a.input)
    h, w = frame.shape[:2]
    lut = ((np.arange(256) / 255.0) ** a.gamma * 255.0).astype(np.uint8)
    det = YoloOnnxDetector(a.model, 640, a.conf, 0.45, ["hoop"],
                           rotations=a.rotations, tta_min_votes=1)
    history = deque(maxlen=8)
    stats = {"frames": 0, "frames_with_boxes": 0, "boxes": 0, "scores": []}

    log = open(a.output + ".ffmpeg.log", "wb")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-r", f"{fps:.6f}", "-i", "-", "-i", a.input,
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-t", f"{n / fps:.6f}",
        "-movflags", "+faststart", a.output,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
    t0 = time.time()
    idx = 0
    try:
        while True:
            gray = cv2.LUT(frame, lut)
            dets = det.detect(gray)
            boxes = [(d["x1"], d["y1"], d["x2"], d["y2"]) for d in dets]
            history.append(boxes)
            shown = []
            for d, b in zip(dets, boxes):
                votes = sum(1 for fr in history if any(iou(b, q) > 0.5 for q in fr))
                if votes < a.votes:
                    continue
                if (d["x2"] - d["x1"]) / max(1e-6, d["y2"] - d["y1"]) < a.min_aspect:
                    continue
                shown.append((d, votes))
            if shown:
                stats["frames_with_boxes"] += 1
                stats["boxes"] += len(shown)
                stats["scores"].append(max(d["score"] for d, _ in shown))
            disp = cv2.LUT(frame, lut)
            for d, votes in shown:
                cv2.rectangle(disp, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])),
                              (0, 255, 0), 4)
                cv2.putText(disp, "%.2f (%d/8)" % (d["score"], votes),
                            (int(d["x1"]), max(32, int(d["y1"]) - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            header = ("gamma %.1f | conf>=%.2f | TTA %d | temporal %d/8 | "
                      "display w/h>=%.1f | boxes %d | %d/%d") % (
                a.gamma, a.conf, a.rotations, a.votes, a.min_aspect, len(shown), idx + 1, n)
            cv2.putText(disp, header, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
            proc.stdin.write(disp.tobytes())
            idx += 1
            if idx % 60 == 0:
                print("%d/%d boxes=%d" % (idx, n, len(shown)), flush=True)
            if idx >= n:
                break
            ok, frame = cap.read()
            if not ok:
                break
    finally:
        cap.release()
        proc.stdin.close()
        rc = proc.wait()
        log.close()
    stats["frames"] = idx
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    stats["rate"] = round(stats["frames_with_boxes"] / max(1, idx), 4)
    stats["mean_score"] = round(float(np.mean(stats["scores"])), 4) if stats["scores"] else 0.0
    stats["ffmpeg_rc"] = rc
    with open(a.output + ".json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()

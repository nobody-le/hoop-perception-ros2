"""Minimal YOLOv8 ONNX detector.

Prefers ONNX Runtime (more robust than OpenCV DNN for YOLO exports), with
OpenCV DNN as a fallback. Training is done with Ultralytics; the ROS 2 node
does not depend on PyTorch.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import cv2
import numpy as np


_ROT_CODES = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _rotate_image(image: np.ndarray, k: int) -> np.ndarray:
    if k % 4 == 0:
        return image
    return cv2.rotate(image, _ROT_CODES[k % 4])


def _map_box_from_rotated(box, width: int, height: int, k: int):
    """Map a box in the k*90-degree rotated image back to the original frame."""
    x1, y1, x2, y2 = box
    k %= 4
    if k == 1:  # 90 deg clockwise: (x', y') = (H-1-y, x)
        x1, y1, x2, y2 = y1, height - 1 - x2, y2, height - 1 - x1
    elif k == 2:
        x1, y1, x2, y2 = width - 1 - x2, height - 1 - y2, width - 1 - x1, height - 1 - y1
    elif k == 3:  # 90 deg counter-clockwise: (x', y') = (y, W-1-x)
        x1, y1, x2, y2 = width - 1 - y2, x1, width - 1 - y1, x2
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


class YoloOnnxDetector:
    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
        rotations: int = 1,
        tta_min_votes: int = 1,
        dedup_iou: float = 0.2,
        dedup_ioa: float = 0.5,
    ) -> None:
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        self.model_path = model_path
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_names = list(class_names) if class_names else ["hoop"]
        self.rotations = max(1, min(4, int(rotations)))
        self.tta_min_votes = max(1, min(4, int(tta_min_votes)))
        self.dedup_iou = float(dedup_iou)
        self.dedup_ioa = float(dedup_ioa)
        self.ort_session = None
        self.ort_input = None
        try:
            import onnxruntime as ort

            self.ort_session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
            self.ort_input = self.ort_session.get_inputs()[0].name
        except Exception:
            self.ort_session = None
        if self.ort_session is None:
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            self.net = None

    def _letterbox(self, image: np.ndarray):
        h, w = image.shape[:2]
        r = min(self.input_size / float(w), self.input_size / float(h))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        dw = (self.input_size - nw) // 2
        dh = (self.input_size - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized
        return canvas, r, dw, dh

    def _detect_single(self, image_bgr: np.ndarray) -> List[dict]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        canvas, r, dw, dh = self._letterbox(image_bgr)
        if self.ort_session is not None:
            rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
            blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
            out = self.ort_session.run(None, {self.ort_input: blob})[0]
        else:
            blob = cv2.dnn.blobFromImage(
                canvas,
                scalefactor=1.0 / 255.0,
                size=(self.input_size, self.input_size),
                mean=(0, 0, 0),
                swapRB=True,
                crop=False,
            )
            self.net.setInput(blob)
            out = self.net.forward()
        pred = np.asarray(out)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            return []
        # YOLOv8 exports (4+nc, N); some exports are (N, 4+nc).
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        if pred.shape[1] < 5:
            return []
        scores_all = pred[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        scores = scores_all[np.arange(scores_all.shape[0]), class_ids]
        keep = scores >= self.conf_threshold
        if not np.any(keep):
            return []
        boxes_xywh = pred[keep, :4]
        scores = scores[keep]
        class_ids = class_ids[keep]

        # Convert cx,cy,w,h (letterbox pixels) to x,y,w,h for NMS.
        boxes_nms = []
        for (cx, cy, bw, bh) in boxes_xywh:
            boxes_nms.append([float(cx - bw / 2.0), float(cy - bh / 2.0), float(bw), float(bh)])

        idx = cv2.dnn.NMSBoxes(
            boxes_nms,
            scores.tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )
        if idx is None or len(idx) == 0:
            return []
        if isinstance(idx, np.ndarray):
            idx = idx.flatten().tolist()

        detections = []
        h, w = image_bgr.shape[:2]
        for i in idx:
            x, y, bw, bh = boxes_nms[int(i)]
            x1 = (x - dw) / r
            y1 = (y - dh) / r
            x2 = (x + bw - dw) / r
            y2 = (y + bh - dh) / r
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(0.0, min(float(w - 1), x2))
            y2 = max(0.0, min(float(h - 1), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(class_ids[int(i)])
            name = self.class_names[cid] if cid < len(self.class_names) else str(cid)
            detections.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "score": float(scores[int(i)]),
                    "class_id": cid,
                    "class_name": name,
                }
            )
        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections

    def detect(self, image_bgr: np.ndarray) -> List[dict]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        if self.rotations <= 1:
            return self._detect_single(image_bgr)

        h, w = image_bgr.shape[:2]
        candidates = []
        for k in range(4):
            for det in self._detect_single(_rotate_image(image_bgr, k)):
                x1, y1, x2, y2 = _map_box_from_rotated(
                    (det["x1"], det["y1"], det["x2"], det["y2"]), w, h, k
                )
                candidates.append(
                    {
                        "box": [x1, y1, x2, y2],
                        "score": det["score"],
                        "rotation": k,
                        "det": det,
                    }
                )
        if not candidates:
            return []

        def box_iou(a, b):
            ix1 = max(a[0], b[0])
            iy1 = max(a[1], b[1])
            ix2 = min(a[2], b[2])
            iy2 = min(a[3], b[3])
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / ua if ua > 0 else 0.0

        candidates.sort(key=lambda c: c["score"], reverse=True)
        clusters: List[dict] = []
        for cand in candidates:
            for cluster in clusters:
                if cand["rotation"] in cluster["rotations"]:
                    continue
                if box_iou(cand["box"], cluster["box"]) > 0.5:
                    cluster["rotations"].add(cand["rotation"])
                    cluster["scores"].append(cand["score"])
                    break
            else:
                clusters.append(
                    {
                        "box": cand["box"],
                        "det": cand["det"],
                        "rotations": {cand["rotation"]},
                        "scores": [cand["score"]],
                    }
                )

        detections = []
        for cluster in clusters:
            if len(cluster["rotations"]) < self.tta_min_votes:
                continue
            det = dict(cluster["det"])
            det["x1"], det["y1"], det["x2"], det["y2"] = cluster["box"]
            det["score"] = float(np.mean(cluster["scores"]))
            detections.append(det)
        # Greedy suppression: overlapping (IoU) or mostly-contained (IoA)
        # duplicate boxes collapse into the best one. Equal scores keep the
        # larger box, which is the more complete rim outline.
        detections.sort(
            key=lambda d: (d["score"], (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])),
            reverse=True,
        )
        kept = []
        for cand in detections:
            cx1, cy1, cx2, cy2 = cand["x1"], cand["y1"], cand["x2"], cand["y2"]
            carea = (cx2 - cx1) * (cy2 - cy1)
            dup = False
            for idx, k in enumerate(kept):
                kw = k["x2"] - k["x1"]
                kh = k["y2"] - k["y1"]
                karea = kw * kh
                ix1, iy1 = max(cx1, k["x1"]), max(cy1, k["y1"])
                ix2, iy2 = min(cx2, k["x2"]), min(cy2, k["y2"])
                inter = 0.0
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                iou = inter / (carea + karea - inter) if inter > 0 else 0.0
                ioa = inter / min(carea, karea) if inter > 0 else 0.0
                if ioa >= self.dedup_ioa:
                    # Nested duplicate: keep the larger, more complete rim box.
                    if carea > karea:
                        kept[idx] = cand
                    dup = True
                    break
                if iou >= self.dedup_iou:
                    dup = True
                    break
                # Adjacent duplicate (rim bar and net opening detected as two
                # boxes): boxes that touch or nearly touch on both axes are
                # treated as one object; the larger box wins.
                w = max(cx2 - cx1, kw)
                h = max(cy2 - cy1, kh)
                w_gap = max(0.0, max(cx1, k["x1"]) - min(cx2, k["x2"]))
                h_gap = max(0.0, max(cy1, k["y1"]) - min(cy2, k["y2"]))
                if w_gap <= 0.5 * w and h_gap <= 0.6 * h:
                    if carea > karea:
                        kept[idx] = cand
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        return kept

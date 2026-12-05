"""Geometry helpers for depth images.

Depth images are expected in metres after :func:`depth_to_meters`.
Camera intrinsics use the ROS row-major order:
    [fx, 0, cx, 0, fy, cy, 0, 0, 1]
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def resolve_roi(roi, width: int, height: int) -> Tuple[int, int, int, int]:
    """Clamp a sensor_msgs/RegionOfInterest to image bounds.

    A zero width or height means "whole image". The returned bounds are
    half-open: x0 <= u < x1, y0 <= v < y1.
    """
    if roi is None:
        return 0, 0, width, height

    x = int(roi.x_offset)
    y = int(roi.y_offset)
    w = int(roi.width)
    h = int(roi.height)
    if w <= 0 or h <= 0:
        return 0, 0, width, height

    x0 = max(0, min(x, width - 1))
    y0 = max(0, min(y, height - 1))
    x1 = max(x0 + 1, min(x + w, width))
    y1 = max(y0 + 1, min(y + h, height))
    return x0, y0, x1, y1


def depth_to_meters(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Convert a depth image to float32 metres.

    Supported encodings are 16UC1/mono16 (millimetres) and 32FC1 (metres).
    """
    arr = np.asarray(depth)
    if encoding in ("16UC1", "mono16"):
        return arr.astype(np.float32) / 1000.0
    if encoding in ("32FC1",):
        return arr.astype(np.float32)
    raise ValueError(f"unsupported depth encoding: {encoding}")


def depth_stats(
    depth_m: np.ndarray,
    bounds: Tuple[int, int, int, int],
    min_depth_m: float,
    max_depth_m: float,
) -> Optional[dict]:
    """Return robust depth statistics for a ROI, or None if no valid pixel."""
    x0, y0, x1, y1 = bounds
    roi = depth_m[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    valid = np.isfinite(roi) & (roi > min_depth_m) & (roi < max_depth_m)
    values = roi[valid]
    if values.size == 0:
        return None
    return {
        "median_m": float(np.median(values)),
        "mean_m": float(np.mean(values)),
        "std_m": float(np.std(values)),
        "min_m": float(np.min(values)),
        "max_m": float(np.max(values)),
        "valid_ratio": float(values.size / roi.size),
        "count": int(values.size),
    }


def backproject_roi(
    depth_m: np.ndarray,
    K: np.ndarray,
    bounds: Tuple[int, int, int, int],
    min_depth_m: float,
    max_depth_m: float,
    stride: int = 1,
) -> np.ndarray:
    """Back-project valid ROI pixels to camera-frame 3D points (N, 3)."""
    fx, fy = float(K[0]), float(K[4])
    cx, cy = float(K[2]), float(K[5])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("invalid camera intrinsics: fx/fy is zero")

    x0, y0, x1, y1 = bounds
    step = max(1, int(stride))
    ys, xs = np.mgrid[y0:y1:step, x0:x1:step]
    z = depth_m[y0:y1:step, x0:x1:step]
    valid = np.isfinite(z) & (z > min_depth_m) & (z < max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)

    zz = z[valid].astype(np.float64)
    xx = (xs[valid].astype(np.float64) - cx) * zz / fx
    yy = (ys[valid].astype(np.float64) - cy) * zz / fy
    return np.column_stack((xx, yy, zz))


def fit_plane(points: np.ndarray) -> Optional[dict]:
    """Fit a plane with SVD.

    Returns normal (unit, z <= 0), centroid, and RMS residual in metres.
    The sign convention makes the normal point toward the camera for a
    front-facing wall.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3:
        return None
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vt[-1]
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        return None
    normal = normal / norm
    if normal[2] > 0.0:
        normal = -normal
    distances = (pts - centroid) @ normal
    rms = float(np.sqrt(np.mean(distances * distances)))
    return {
        "normal": normal,
        "centroid": centroid,
        "rms_m": rms,
        "num_points": int(pts.shape[0]),
    }


def normal_angle_deg(normal: np.ndarray) -> float:
    """Angle between a plane normal and the optical axis, in degrees."""
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return float("nan")
    c = abs(float(n[2])) / norm
    c = max(-1.0, min(1.0, c))
    return float(np.degrees(np.arccos(c)))

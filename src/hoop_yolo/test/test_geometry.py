import math

import cv2
import numpy as np
import pytest

from hoop_yolo.geometry import (
    circle_points,
    ellipse_points,
    pose_from_ellipse,
    project_points,
)

K = np.array([570.34, 0.0, 319.5, 0.0, 570.34, 239.5, 0.0, 0.0, 1.0]).reshape(3, 3)
D = 0.45


def make_ellipse(center, normal, noise_px=0.0, n=200):
    pts3 = circle_points(np.asarray(center, float), np.asarray(normal, float), D / 2.0, n=n)
    uv = project_points(pts3, K)
    if noise_px:
        rng = np.random.default_rng(7)
        uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
    return cv2.fitEllipse(uv.astype(np.float32).reshape(-1, 1, 2))


@pytest.mark.parametrize("depth", [1.0, 1.5, 2.0, 3.0, 5.0])
def test_circle_pose_noise_free(depth):
    center = np.array([0.05, -0.02, depth])
    normal = np.array([0.02, 0.05, -0.998])
    ellipse = make_ellipse(center, normal, noise_px=0.0)
    pose = pose_from_ellipse(ellipse, K, D)
    assert pose is not None
    err = np.linalg.norm(pose["center"] - center)
    assert err < 0.005, err


@pytest.mark.parametrize("depth", [1.0, 1.5, 2.0, 3.0, 5.0])
def test_circle_pose_subpixel_noise(depth):
    center = np.array([0.05, -0.02, depth])
    normal = np.array([0.02, 0.05, -0.998])
    ellipse = make_ellipse(center, normal, noise_px=0.2)
    pose = pose_from_ellipse(ellipse, K, D)
    assert pose is not None
    err = np.linalg.norm(pose["center"] - center)
    assert err < 0.010, err


def test_ellipse_points_roundtrip():
    center = (320.0, 240.0)
    ellipse = (center, (200.0, 100.0), 30.0)
    pts = ellipse_points(ellipse, n=360)
    fitted = cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))
    assert fitted[0][0] == pytest.approx(center[0], abs=0.2)
    assert fitted[0][1] == pytest.approx(center[1], abs=0.2)
    assert max(fitted[1]) == pytest.approx(200.0, abs=0.5)
    assert min(fitted[1]) == pytest.approx(100.0, abs=0.5)

import math

import numpy as np
import pytest
from sensor_msgs.msg import RegionOfInterest

from hoop_depth_tools.geometry import (
    backproject_roi,
    depth_stats,
    depth_to_meters,
    fit_plane,
    normal_angle_deg,
    resolve_roi,
)

K = np.array([500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0])


def test_depth_to_meters_16uc1():
    depth = np.array([[1000, 0], [2500, 400]], dtype=np.uint16)
    out = depth_to_meters(depth, "16UC1")
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(1.0)
    assert out[1, 0] == pytest.approx(2.5)


def test_resolve_roi_clamps_and_defaults():
    assert resolve_roi(None, 640, 480) == (0, 0, 640, 480)
    roi = RegionOfInterest(x_offset=630, y_offset=470, width=50, height=50)
    assert resolve_roi(roi, 640, 480) == (630, 470, 640, 480)
    zero = RegionOfInterest(x_offset=10, y_offset=10, width=0, height=0)
    assert resolve_roi(zero, 640, 480) == (0, 0, 640, 480)


def test_depth_stats_ignores_invalid():
    depth = np.full((10, 10), 1.0, dtype=np.float32)
    depth[0:2, :] = 0.0
    depth[2:4, :] = 9.0
    stats = depth_stats(depth, (0, 0, 10, 10), 0.1, 2.5)
    assert stats is not None
    assert stats["count"] == 60
    assert stats["valid_ratio"] == pytest.approx(0.6)
    assert stats["median_m"] == pytest.approx(1.0)


def test_backproject_center_pixel():
    depth = np.ones((480, 640), dtype=np.float32)
    pts = backproject_roi(depth, K, (310, 230, 331, 251), 0.1, 2.5)
    assert pts.shape[1] == 3
    np.testing.assert_allclose(pts[:, 2], 1.0)
    # ROI is symmetric around the principal point, so x/y medians are ~0.
    assert abs(float(np.median(pts[:, 0]))) < 1e-6
    assert abs(float(np.median(pts[:, 1]))) < 1e-6


def test_fit_plane_flat_wall():
    xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, 30), np.linspace(-0.2, 0.2, 30))
    zs = np.full_like(xs, 1.0)
    pts = np.column_stack((xs.ravel(), ys.ravel(), zs.ravel()))
    plane = fit_plane(pts)
    assert plane is not None
    assert plane["rms_m"] < 1e-9
    assert abs(plane["normal"][0]) < 1e-9
    assert abs(plane["normal"][1]) < 1e-9
    assert plane["normal"][2] == pytest.approx(-1.0)
    assert normal_angle_deg(plane["normal"]) == pytest.approx(0.0)


def test_fit_plane_rejects_too_few_points():
    assert fit_plane(np.zeros((2, 3))) is None


def test_backproject_empty_roi():
    depth = np.zeros((480, 640), dtype=np.float32)
    pts = backproject_roi(depth, K, (0, 0, 640, 480), 0.1, 2.5)
    assert pts.shape == (0, 3)

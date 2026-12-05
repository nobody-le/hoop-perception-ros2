"""Ellipse and known-diameter circle pose estimation.

The rim is modelled as a circle of known inner diameter D.  Its image is an
ellipse.  We solve for the 5-DoF circle pose (3D centre + plane normal) by
matching the projected circle's ellipse parameters to the observed ellipse.

This is the precision path for 1-2 m: the known diameter provides scale, so
the Astra S depth is only an initialiser / sanity check.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares


def ellipse_axes_half(ellipse) -> Tuple[float, float, float, float, float]:
    """Return cx, cy, half_major, half_minor, angle_deg from cv2.fitEllipse."""
    (cx, cy), (major, minor), angle = ellipse
    return float(cx), float(cy), float(major) / 2.0, float(minor) / 2.0, float(angle)


def ellipse_points(ellipse, n: int = 360) -> np.ndarray:
    """Sample points on a cv2.fitEllipse ellipse, shape (n, 2)."""
    cx, cy, a, b, angle = ellipse_axes_half(ellipse)
    t = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    th = math.radians(angle)
    ct, st = math.cos(th), math.sin(th)
    x = cx + a * np.cos(t) * ct - b * np.sin(t) * st
    y = cy + a * np.cos(t) * st + b * np.sin(t) * ct
    return np.column_stack((x, y))


def _normal_from_angles(theta: float, phi: float) -> np.ndarray:
    return np.array(
        [math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)],
        dtype=np.float64,
    )


def _angles_from_normal(n: np.ndarray) -> Tuple[float, float]:
    n = np.asarray(n, dtype=np.float64)
    n = n / max(1e-12, float(np.linalg.norm(n)))
    theta = float(math.acos(max(-1.0, min(1.0, n[2]))))
    phi = float(math.atan2(n[1], n[0]))
    return theta, phi


def _circle_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = normal / max(1e-12, float(np.linalg.norm(normal)))
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(n, u)
    return u, v


def circle_points(
    center: np.ndarray, normal: np.ndarray, radius: float, n: int = 64
) -> np.ndarray:
    u, v = _circle_basis(normal)
    t = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    return np.asarray(center)[None, :] + radius * (
        np.cos(t)[:, None] * u[None, :] + np.sin(t)[:, None] * v[None, :]
    )


def project_points(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = np.asarray(points_cam, dtype=np.float64) @ np.asarray(K, dtype=np.float64).T
    z = p[:, 2:3]
    if np.any(z <= 1e-9):
        raise ValueError("circle point behind the camera")
    return p[:, :2] / z


def _projected_ellipse(params: np.ndarray, K: np.ndarray, radius: float, n: int):
    cx, cy, cz, theta, phi = params
    normal = _normal_from_angles(theta, phi)
    center = np.array([cx, cy, cz], dtype=np.float64)
    pts3 = circle_points(center, normal, radius, n=n)
    uv = project_points(pts3, K)
    if not np.all(np.isfinite(uv)):
        return None
    return cv2.fitEllipse(uv.astype(np.float32).reshape(-1, 1, 2))


def _ellipse_residual(
    params: np.ndarray,
    observed: Tuple[float, float, float, float, float],
    K: np.ndarray,
    radius: float,
    n_circle: int,
) -> np.ndarray:
    proj = _projected_ellipse(params, K, radius, n_circle)
    if proj is None:
        return np.full(5, 1e3, dtype=np.float64)
    pcx, pcy, pa, pb, pang = ellipse_axes_half(proj)
    ocx, ocy, oa, ob, oang = observed
    d_ang = (pang - oang + 90.0) % 180.0 - 90.0
    # Convert angle error to a pixel-like scale so all residuals are comparable.
    ang_scale = max(1.0, (oa + ob) / 2.0)
    return np.array(
        [
            pcx - ocx,
            pcy - ocy,
            pa - oa,
            pb - ob,
            math.radians(d_ang) * ang_scale,
        ],
        dtype=np.float64,
    )


def pose_from_ellipse(
    ellipse,
    K: np.ndarray,
    diameter_m: float,
    z_init: Optional[float] = None,
    normal_prior: Optional[Sequence[float]] = None,
    n_circle: int = 64,
    max_nfev: int = 300,
) -> Optional[dict]:
    """Estimate a circle pose from its image ellipse.

    Parameters
    ----------
    ellipse
        ``cv2.fitEllipse`` output: ((cx, cy), (major, minor), angle_deg).
    K
        3x3 camera intrinsic matrix.
    diameter_m
        Known rim inner diameter.
    z_init
        Optional initial depth along the optical axis. If omitted, estimated
        from the ellipse major axis.
    normal_prior
        Optional camera-frame unit normal (e.g. gravity/IMU prior).

    Returns
    -------
    dict with centre, normal, reprojection_rms_px, cost, covariance, or None.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    observed = ellipse_axes_half(ellipse)
    ocx, ocy, oa, ob, _ = observed
    if oa <= 1.0 or ob <= 1.0:
        return None
    radius = float(diameter_m) / 2.0
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx0, cy0 = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    # The closed-form conic solution is much more reliable than a blind
    # nonlinear fit: it uses the known diameter and the cone axis.
    conic_init = pose_from_ellipse_conic(ellipse, K, diameter_m)
    if conic_init is not None:
        center = np.asarray(conic_init["center"], dtype=np.float64)
        normal = np.asarray(conic_init["normal"], dtype=np.float64)
        theta, phi = _angles_from_normal(normal)
        params = np.array([center[0], center[1], center[2], theta, phi])
        fun = _ellipse_residual(params, observed, K, radius, n_circle)
        rms = float(np.sqrt(np.mean(fun * fun)))
        sigma_px = max(0.3, rms)
        z = float(center[2])
        sigma_xy = z * sigma_px / max(1.0, 0.5 * (fx + fy))
        sigma_z = (z * z) * sigma_px / max(1e-6, 0.5 * (fx + fy) * float(diameter_m))
        return {
            "center": center,
            "normal": normal,
            "reprojection_rms_px": rms,
            "cost": float(np.sum(fun * fun)),
            "covariance": np.diag([sigma_xy**2, sigma_xy**2, sigma_z**2]),
            "params": params,
        }

    if z_init is None or not np.isfinite(z_init) or z_init <= 0.1:
        f = 0.5 * (fx + fy)
        z_init = f * float(diameter_m) / (2.0 * max(oa, ob))
    z_init = float(min(20.0, max(0.15, z_init)))

    ray = np.array([(ocx - cx0) / fx, (ocy - cy0) / fy, 1.0], dtype=np.float64)
    center0 = ray * z_init

    starts = []
    conic_init = pose_from_ellipse_conic(ellipse, K, diameter_m)
    if conic_init is not None:
        center0 = np.asarray(conic_init["center"], dtype=np.float64)
        starts.append(np.asarray(conic_init["normal"], dtype=np.float64))
    if normal_prior is not None:
        starts.append(np.asarray(normal_prior, dtype=np.float64))
    starts.extend([np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])])

    bounds = (
        np.array([-5.0, -5.0, 0.15, 1e-3, -math.pi]),
        np.array([5.0, 5.0, 20.0, math.pi - 1e-3, math.pi]),
    )

    best = None
    for n0 in starts:
        theta0, phi0 = _angles_from_normal(n0)
        theta0 = min(max(theta0, 1e-3), math.pi - 1e-3)
        x0 = np.array([center0[0], center0[1], center0[2], theta0, phi0])
        try:
            result = least_squares(
                _ellipse_residual,
                x0,
                args=(observed, K, radius, n_circle),
                bounds=bounds,
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=max_nfev,
            )
        except Exception:
            continue
        if not result.success or not np.all(np.isfinite(result.x)):
            continue
        cost = float(np.sum(result.fun * result.fun))
        if best is None or cost < best["cost"]:
            best = {
                "params": result.x,
                "cost": cost,
                "fun": result.fun,
                "result": result,
            }

    if best is None:
        return None

    x = best["params"]
    center = np.array([x[0], x[1], x[2]], dtype=np.float64)
    normal = _normal_from_angles(x[3], x[4])
    if normal[2] > 0.0:
        normal = -normal

    rms = float(np.sqrt(np.mean(best["fun"] ** 2)))

    # Approximate covariance: lateral from pixel accuracy, depth from the
    # known-diameter triangulation lever arm.  This is deliberately simple;
    # the tracker inflates it with mode/distance.
    sigma_px = max(0.2, rms)
    z = float(center[2])
    sigma_xy = z * sigma_px / max(1.0, 0.5 * (fx + fy))
    sigma_z = (z * z) * sigma_px / max(1e-6, 0.5 * (fx + fy) * float(diameter_m))
    cov = np.diag([sigma_xy**2, sigma_xy**2, sigma_z**2])

    return {
        "center": center,
        "normal": normal,
        "reprojection_rms_px": rms,
        "cost": best["cost"],
        "covariance": cov,
        "params": x,
    }


def fit_ellipse_from_mask(mask: np.ndarray, min_area: float = 50.0):
    """Fit an ellipse to the largest contour of a binary mask."""
    m = np.asarray(mask)
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area or len(contour) < 5:
        return None
    return cv2.fitEllipse(contour)


def fit_ellipse_from_points(points: np.ndarray):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if pts.shape[0] < 5:
        return None
    return cv2.fitEllipse(pts)


def conic_from_ellipse(ellipse, n: int = 180) -> Optional[np.ndarray]:
    """Return the 3x3 conic matrix of a cv2.fitEllipse ellipse."""
    pts = ellipse_points(ellipse, n=n)
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack((x * x, x * y, y * y, x, y, np.ones_like(x)))
    try:
        _, _, vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    c = vt[-1]
    C = np.array(
        [
            [c[0], c[1] / 2.0, c[3] / 2.0],
            [c[1] / 2.0, c[2], c[4] / 2.0],
            [c[3] / 2.0, c[4] / 2.0, c[5]],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(C)):
        return None
    return C


def pose_from_ellipse_conic(
    ellipse, K: np.ndarray, diameter_m: float
) -> Optional[dict]:
    """Closed-form circle pose from the ellipse conic.

    The image ellipse back-projects to a right circular cone.  Its unique
    axis is the line from the camera to the circle centre; the cone aperture
    and the known radius give the centre distance.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    C = conic_from_ellipse(ellipse)
    if C is None:
        return None
    Q = K.T @ C @ K
    Q = 0.5 * (Q + Q.T)
    try:
        w, V = np.linalg.eigh(Q)
    except np.linalg.LinAlgError:
        return None
    w = np.asarray(w, dtype=np.float64)
    # One eigenvalue has a unique sign; the other two are equal in theory.
    pos = np.where(w > 0)[0]
    neg = np.where(w < 0)[0]
    if len(pos) == 1:
        axis_idx = int(pos[0])
        perp = w[neg]
    elif len(neg) == 1:
        axis_idx = int(neg[0])
        perp = w[pos]
    else:
        return None
    lam_axis = float(w[axis_idx])
    lam_perp = float(np.mean(perp))
    if lam_axis * lam_perp >= 0.0 or abs(lam_perp) < 1e-15:
        return None
    tan2 = -lam_axis / lam_perp
    if tan2 <= 0.0 or not np.isfinite(tan2):
        return None
    tan_alpha = math.sqrt(tan2)
    if tan_alpha < 1e-6:
        return None
    radius = float(diameter_m) / 2.0
    d = radius / tan_alpha
    n = V[:, axis_idx]
    n = n / max(1e-12, float(np.linalg.norm(n)))
    if n[2] < 0.0:
        n = -n
    center = n * d
    # Plane normal points toward the camera for a front-facing rim.
    normal = -n if n[2] > 0.0 else n
    return {
        "center": center,
        "normal": normal,
        "axis": n,
        "distance": d,
        "tan_alpha": tan_alpha,
    }

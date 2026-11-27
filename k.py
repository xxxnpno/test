"""Estimate Ingenuity’s final position and velocity with a Kalman filter."""
from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanState:
    x: np.ndarray
    P: np.ndarray
    F: np.ndarray
    R: np.ndarray
    z: np.ndarray
    H: np.ndarray


def kalman_filter(s):
    """Predict state and covariance, then correct using the observation."""
    s.x = s.F @ s.x
    s.P = s.F @ s.P @ s.F.T
    PHt = s.P @ s.H.T
    K = np.linalg.solve(s.H @ PHt + s.R, PHt.T).T
    s.x = s.x + K @ (s.z - s.H @ s.x)
    s.P = s.P - K @ PHt.T
    return s, K


def ingenuity(o, sigma, dt=1.0):
    """Return final [position..., velocity...] from equally spaced coordinates.

    sigma is the measurement standard deviation and dt the sample interval.
    """
    o = np.asarray(o, dtype=float)
    if o.ndim != 2 or len(o) < 2 or o.shape[1] not in (2, 3) or not np.isfinite(o).all():
        raise ValueError("Expected at least two finite rows of 2D or 3D coordinates.")
    if not np.isfinite([sigma, dt]).all() or min(sigma, dt) <= 0:
        raise ValueError("sigma and dt must be positive and finite.")

    I = np.eye(o.shape[1])
    F = np.block([[I, dt * I], [np.zeros_like(I), I]])
    H = np.hstack((I, np.zeros_like(I)))  # The sensor only measures position.
    P = sigma**2 * np.block([[I, I / dt], [I / dt, 2 * I / dt**2]])
    s = KalmanState(np.r_[o[1], (o[1] - o[0]) / dt], P, F, sigma**2 * I, o[1], H)
    for position in o[2:]:
        s.z = position
        s, _ = kalman_filter(s)
    return s.x


if __name__ == "__main__":
    sigma = 0.25  # Position measurement noise
    dt = 1.0     # Sampling interval in seconds
    csv_path = None  # Set to "positions.csv" to load measured coordinates.

    if csv_path is None:
        t = np.arange(30)[:, None] * dt
        truth = [0, 0, 4] + t * [0.6, -0.2, 0.05]
        o = truth + np.random.default_rng(7).normal(0, sigma, truth.shape)
    else:
        # CSV format: header followed by x,y or x,y,z rows.
        o = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)

    print("Final position and velocity:", ingenuity(o, sigma, dt))

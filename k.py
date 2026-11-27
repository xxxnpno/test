"""Track Ingenuity from the position.csv measurements."""
from dataclasses import dataclass
from pathlib import Path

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
    if o.ndim != 2 or len(o) < 2 or o.shape[1] < 2 or not np.isfinite(o).all():
        raise ValueError("Expected at least two finite rows of multi-axis coordinates.")
    if not np.isfinite([sigma, dt]).all() or min(sigma, dt) <= 0:
        raise ValueError("sigma and dt must be positive and finite.")

    n = o.shape[1]
    if n == 2:
        F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)
    elif n == 3:
        F = np.array([
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=float)
    else:
        F = np.eye(2 * n)
        F[:n, n:] = np.eye(n)
    F[:n, n:] *= dt  # New position = position + velocity * dt.
    I = np.eye(n)
    H = np.hstack((I, np.zeros_like(I)))  # Only positions are measured.
    P = sigma**2 * np.block([[I, I / dt], [I / dt, 2 * I / dt**2]])
    s = KalmanState(np.r_[o[1], (o[1] - o[0]) / dt], P, F, sigma**2 * I, o[1], H)
    for position in o[2:]:
        s.z = position
        s, _ = kalman_filter(s)
    return s.x


if __name__ == "__main__":
    sigma = 0.25  # Position measurement noise
    dt = 1.0     # Seconds between measurements
    # One header row, then at least two position coordinates per row.
    o = np.loadtxt(Path(__file__).with_name("position.csv"),
                   delimiter=",", skiprows=1, ndmin=2)
    print("Final position and velocity:", ingenuity(o, sigma, dt))

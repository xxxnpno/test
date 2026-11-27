"""Track a car or Ingenuity from the position.csv measurements."""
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


def car(o, sigma, dt=1.0):
    """Estimate final displacement, velocity and acceleration from one column."""
    o = np.asarray(o, dtype=float).reshape(-1)
    if len(o) < 3 or not np.isfinite(o).all():
        raise ValueError("The car model needs at least three finite position samples.")
    if not np.isfinite([sigma, dt]).all() or min(sigma, dt) <= 0:
        raise ValueError("sigma and dt must be positive and finite.")

    F = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
    H = np.array([[1, 0, 0]])
    # Recover the initial state at the third sample from the first three positions.
    A = np.array([[0, 0, 1], [0.5, -2, 1.5], [1, -2, 1]], dtype=float)
    A[1] /= dt
    A[2] /= dt**2
    s = KalmanState(A @ o[:3], sigma**2 * (A @ A.T), F,
                    np.array([[sigma**2]]), o[2:3], H)
    for position in o[3:]:
        s.z = np.array([position])
        s, _ = kalman_filter(s)
    return s.x


if __name__ == "__main__":
    sigma = 0.25  # Position measurement noise
    dt = 1.0     # Seconds between measurements
    # One header row, then one or more position coordinates per row.
    o = np.loadtxt(Path(__file__).with_name("position.csv"),
                   delimiter=",", skiprows=1, ndmin=2)
    if o.shape[1] == 1:
        print("Final position, velocity and acceleration:", car(o[:, 0], sigma, dt))
    else:
        print("Final position and velocity:", ingenuity(o, sigma, dt))

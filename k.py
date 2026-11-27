"""Probability 3 practice using the teacher's Kalman filter.

Put car.py and car_data.csv next to k.py and run from that folder.
In the supplied car.py, add an indented pass inside its empty for loop
so Python can import the module. Leave kalman_filter unchanged.
"""

import numpy as np
from car import KalmanState, kalman_filter, o


def track_car(o, sigma):
    """Estimate final [displacement, velocity, acceleration] from the CSV positions."""
    # The CSV gives one position per sample and has no timestamp column.
    F = np.array([[1, 1, 0.5], [0, 1, 1], [0, 0, 1]])
    # Only position is measured. Large variances give the other entries little weight.
    R = np.diag([sigma**2, 1e6, 1e6])
    x = np.array([o[1], o[1] - o[0], 0.0])
    s = KalmanState(x=x, P=np.diag([sigma**2, 1.0, 1.0]), F=F, R=R, z=x.copy())

    for position in o[2:]:
        s.z = np.array([position, 0.0, 0.0])
        s, _ = kalman_filter(s)

    return s.x


if __name__ == "__main__":
    print("Displacement, velocity, acceleration:", track_car(o, sigma=0.25))

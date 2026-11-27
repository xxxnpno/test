"""Practice: track a cart from noisy observations of position and velocity."""

import numpy as np


def track_cart(observations, dt, position_noise, speed_noise):
    """Return the final [position, velocity] estimate from an (n, 2) array."""
    transition = np.array([[1, dt], [0, 1]])
    noise = np.diag([position_noise**2, speed_noise**2])
    state, covariance = observations[0].copy(), noise.copy()

    for measurement in observations[1:]:
        state = transition @ state
        covariance = transition @ covariance @ transition.T
        gain = np.linalg.solve(covariance + noise, covariance.T).T
        state = state + gain @ (measurement - state)
        covariance = covariance - gain @ covariance

    return state


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    seconds = np.arange(40)
    truth = np.column_stack((10 + 2 * seconds, np.full(40, 2.0)))
    observations = truth + rng.normal(size=truth.shape) * [4, 0.8]
    print("Final truth:", truth[-1])
    print("Last observation:", observations[-1].round(2))
    print("Filtered state:", track_cart(observations, 1, 4, 0.8).round(2))

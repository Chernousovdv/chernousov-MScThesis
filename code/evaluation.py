"""Point forecast errors for one regularly sampled series."""

import numpy as np
from numpy.typing import ArrayLike


def evaluate(actual: ArrayLike, forecast: ArrayLike) -> dict[str, float]:
    """Return MAE and RMSE in the units of the observations."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(forecast, dtype=float)
    if y.ndim != 1 or y.size == 0 or y.shape != yhat.shape:
        raise ValueError("Expected two nonempty vectors of the same length.")
    if not (np.isfinite(y).all() and np.isfinite(yhat).all()):
        raise ValueError("Observations and forecasts must be finite.")
    errors = yhat - y
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
    }

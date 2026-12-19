"""Median forecasts from the public Chronos-2 checkpoint."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import checkpoint, inputs

REPO = "amazon/chronos-2"
REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"


def forecast(history: ArrayLike, horizon: int) -> NDArray[np.float32]:
    """Compute one median per future time step, using the CPU."""
    values, steps = inputs(history, horizon)
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained(
        checkpoint(REPO, REVISION), device_map="cpu", local_files_only=True
    )
    quantiles, _ = pipeline.predict_quantiles(
        inputs=[values], prediction_length=steps, quantile_levels=[0.5]
    )
    # Each series has axes (variable, time, quantile).
    return quantiles[0][0, :, 0].detach().float().cpu().numpy().copy()

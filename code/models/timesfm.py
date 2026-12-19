"""Median forecasts from the public TimesFM 2.5 checkpoint."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import checkpoint, inputs

REPO = "google/timesfm-2.5-200m-pytorch"
REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"


def forecast(history: ArrayLike, horizon: int) -> NDArray[np.float32]:
    """Compute one median per future time step without fine-tuning."""
    values, steps = inputs(history, horizon)
    from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

    model = TimesFM_2p5_200M_torch.from_pretrained(
        checkpoint(REPO, REVISION), local_files_only=True, torch_compile=False
    )
    model.compile(
        ForecastConfig(
            max_context=512, max_horizon=128, per_core_batch_size=1,
            normalize_inputs=True, fix_quantile_crossing=True,
        )
    )
    median, _ = model.forecast(horizon=steps, inputs=[values])
    return np.asarray(median[0], dtype=np.float32).copy()

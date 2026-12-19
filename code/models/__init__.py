"""A shared interface for univariate median forecasts."""

from operator import index

import numpy as np
from huggingface_hub import snapshot_download
from numpy.typing import ArrayLike, NDArray


def checkpoint(repo: str, revision: str) -> str:
    """Fetch only configuration and tensors from a pinned, public model revision."""
    return snapshot_download(
        repo_id=repo,
        revision=revision,
        allow_patterns=["config.json", "model.safetensors"],
        token=False,
    )


def inputs(history: ArrayLike, horizon: int) -> tuple[NDArray[np.float32], int]:
    """Apply the same context and forecast limits to both models."""
    values = np.asarray(history, dtype=np.float32)
    if values.ndim != 1 or not 1 <= values.size <= 512 or not np.isfinite(values).all():
        raise ValueError("Provide 1 to 512 finite observations in chronological order.")
    if isinstance(horizon, (bool, np.bool_)) or not 1 <= index(horizon) <= 128:
        raise ValueError("The forecast horizon must be an integer from 1 to 128.")
    return values.copy(), index(horizon)

"""V2.1 11-channel input encoder for FLOODLINE AI.

Preserves the (11, 15, 15) float32 tensor shape and channel indices of V2,
while reserving channel 5 (previously relocate_residents) as an explicit zero
channel so resident relocation never alters hydrological flood-depth inputs.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ai.encoding_v2 import CHANNELS_V2, GRID_SIZE, encode_city_v2

SCHEMA_VERSION_V2_1 = "v2.1"

CHANNELS_V2_1 = [
    *CHANNELS_V2[:5],
    "reserved_zero_relocation",
    *CHANNELS_V2[6:],
]


def to_v2_1_inputs(X: np.ndarray) -> np.ndarray:
    """Return a float32 copy of a V2 input tensor with channel 5 zeroed."""
    arr = np.asarray(X, dtype=np.float32).copy()
    if arr.ndim == 3 and arr.shape == (len(CHANNELS_V2_1), GRID_SIZE, GRID_SIZE):
        arr[5, :, :] = 0.0
    elif arr.ndim == 4 and arr.shape[1:] == (len(CHANNELS_V2_1), GRID_SIZE, GRID_SIZE):
        arr[:, 5, :, :] = 0.0
    else:
        raise ValueError(f"Expected (11,15,15) or (N,11,15,15), got {arr.shape}")
    return arr


def encode_city_v2_1(city_state: Any, rainfall_mm: float) -> np.ndarray:
    """Encode a dry 15x15 city and rainfall into (11, 15, 15) float32 with channel 5 == 0."""
    x = encode_city_v2(city_state, rainfall_mm)
    x[5, :, :] = 0.0
    return x


def encode_batch_v2_1(
    city_states: Sequence[Any],
    rainfalls_mm: Sequence[float],
) -> np.ndarray:
    """Encode a batch of dry cities and rainfalls into (N, 11, 15, 15) float32 with channel 5 == 0."""
    if len(city_states) != len(rainfalls_mm):
        raise ValueError("city_states and rainfalls_mm must have the same length")
    batch = np.empty((len(city_states), len(CHANNELS_V2_1), GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for idx, (city_state, rain) in enumerate(zip(city_states, rainfalls_mm)):
        batch[idx] = encode_city_v2_1(city_state, rain)
    return batch

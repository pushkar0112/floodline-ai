"""Shard-backed dataset access.

RAM on the demo machine is the binding constraint (~2 GB free), so nothing is
loaded wholesale: shards are memory-mapped and only a few are kept open at once.

Row order inside a shard is generation order; the plan is prefix-stable, so
"the first N scenarios" is a well-defined subset for the scaling study.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .generate import SHARD_DIR, SHARD_SIZE, shard_files

ROOT = Path(__file__).resolve().parents[1]


def plan_row_ids(target: int) -> list[int]:
    """Plan indices for a target size (block layout: 70 train, 15 val, 15 test)."""
    from .plan import build_plan
    return [row["index"] for row in build_plan(target)]


def _shard_meta(index: int) -> dict:
    _, _, meta_path = shard_files(index)
    with np.load(meta_path, allow_pickle=False) as meta:
        return {key: np.asarray(meta[key]) for key in meta.files}


def collect_index(partition: str, max_plan_rows: int | None = None,
                  subpopulation: str | None = None) -> list[tuple[int, int]]:
    """Positions ``(shard, offset)`` for one partition.

    ``max_plan_rows`` restricts to the prefix of the plan used by the scaling
    study, so a 5k run sees exactly the first 5k planned scenarios.
    """
    entries: list[tuple[int, int]] = []
    limit = max_plan_rows if max_plan_rows is not None else 10**9
    for shard_index in range(0, 1000):
        _, _, meta_path = shard_files(shard_index)
        if not meta_path.exists():
            break
        meta = _shard_meta(shard_index)
        partitions = meta["partition"]
        subpopulations = meta["split"]
        plan_indices = meta["plan_index"]
        for offset in range(len(partitions)):
            if plan_indices[offset] >= limit:
                continue
            if str(partitions[offset]) != partition:
                continue
            if subpopulation is not None and str(subpopulations[offset]) != subpopulation:
                continue
            entries.append((shard_index, offset))
    return entries


class ShardDataset(Dataset):
    """Memory-mapped view over shards with a small open-file cache."""

    def __init__(self, entries: list[tuple[int, int]], cache_size: int = 3):
        self.entries = entries
        self.cache_size = cache_size
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._order: list[int] = []

    def __len__(self) -> int:
        return len(self.entries)

    def _open(self, shard_index: int):
        if shard_index in self._cache:
            return self._cache[shard_index]
        x_path, y_path, _ = shard_files(shard_index)
        pair = (np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r"))
        self._cache[shard_index] = pair
        self._order.append(shard_index)
        while len(self._order) > self.cache_size:
            evicted = self._order.pop(0)
            self._cache.pop(evicted, None)
        return pair

    def __getitem__(self, item: int):
        shard_index, offset = self.entries[item]
        x, y = self._open(shard_index)
        features = torch.from_numpy(np.ascontiguousarray(x[offset], dtype=np.float32))
        target = torch.from_numpy(np.ascontiguousarray(y[offset], dtype=np.float32))
        return features, target.unsqueeze(0)


def iter_batches(entries, batch_size: int = 128, shuffle: bool = True,
                 seed: int = 0):
    """Batches streamed one shard at a time.

    A per-sample ``DataLoader`` over memory maps reopens shards constantly and
    measured only ~890 samples/s here, slower than the model itself. Loading a
    whole 21 MB shard into RAM and shuffling within it keeps memory bounded
    (~24 MB) and removes the shard-thrash; shard order is reshuffled each epoch.
    """
    rng = np.random.default_rng(seed)
    groups: dict[int, list[int]] = {}
    for shard_index, offset in entries:
        groups.setdefault(shard_index, []).append(offset)
    order = list(groups)
    if shuffle:
        rng.shuffle(order)
    for shard_index in order:
        offsets = np.asarray(groups[shard_index], dtype=np.int64)
        if shuffle:
            rng.shuffle(offsets)
        x_path, y_path, _ = shard_files(shard_index)
        x = np.load(x_path)
        y = np.load(y_path)
        for start in range(0, len(offsets), batch_size):
            selection = offsets[start:start + batch_size]
            yield (torch.from_numpy(np.ascontiguousarray(x[selection])),
                   torch.from_numpy(np.ascontiguousarray(y[selection])).unsqueeze(1))
        del x, y


def loader(entries, batch_size: int = 128, shuffle: bool = True,
           seed: int = 0, workers: int = 0):
    """Compatibility wrapper around :func:`iter_batches`."""
    return iter_batches(entries, batch_size=batch_size, shuffle=shuffle, seed=seed)


def gather(entries, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Materialise a subset in RAM (only for evaluation subsets that fit)."""
    entries = entries if limit is None else entries[:limit]
    x = np.empty((len(entries), 12, 15, 15), dtype=np.float32)
    y = np.empty((len(entries), 15, 15), dtype=np.float32)
    for position, (shard_index, offset) in enumerate(entries):
        x_path, y_path, _ = shard_files(shard_index)
        x[position] = np.load(x_path, mmap_mode="r")[offset]
        y[position] = np.load(y_path, mmap_mode="r")[offset]
    return x, y


def load_v1_test() -> tuple[np.ndarray, np.ndarray]:
    """The original 750-sample V1 test split, encoded for the V1 contract.

    Returns ``(x10, y)`` where ``x10`` has the deployed 10-channel layout.
    """
    path = ROOT / "data" / "flood_dataset.npz"
    if not path.exists():
        raise FileNotFoundError(f"V1 dataset missing: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        x = data["x_test"] if "x_test" in keys else data["X_test"]
        y = data["y_test"] if "y_test" in keys else data["Y_test"]
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 4:
        y = y[:, 0]
    return x, y

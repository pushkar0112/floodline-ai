"""Tests for Phase 3.2 Navapur-specific paired dataset generation and validation."""

from __future__ import annotations

from collections import Counter
import json
import numpy as np
import pytest

from ai.encoding_v2_1 import CHANNELS_V2_1
from ai.training.generate_navapur_dataset import (
    DEFAULT_OUTPUT_JSON,
    DEFAULT_OUTPUT_NPZ,
    INTERVENTION_CATEGORIES,
    SIMULATOR_VERSION,
    generate_navapur_dataset,
    validate_navapur_dataset,
)


def test_pilot_dataset_exists_and_passes_strict_validation() -> None:
    assert DEFAULT_OUTPUT_NPZ.exists()
    assert DEFAULT_OUTPUT_JSON.exists()

    summary = validate_navapur_dataset(DEFAULT_OUTPUT_NPZ, DEFAULT_OUTPUT_JSON)
    assert summary["valid"] is True
    assert summary["sample_count"] == 1200
    assert summary["pair_count"] == 600
    assert summary["split_counts"] == {"train": 840, "val": 180, "test": 180}
    assert summary["relocation_pairs_verified"] == 100

    meta = json.loads(DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8"))
    assert meta["simulator_version"] == SIMULATOR_VERSION
    assert meta["channels"] == list(CHANNELS_V2_1)
    assert set(meta["intervention_category_counts"].keys()) == {"baseline", *INTERVENTION_CATEGORIES}
    # All 100/145/195 presets + 300/450/600 + dense 100-300 coverage present
    with np.load(DEFAULT_OUTPUT_NPZ) as data:
        rains = data["rainfall_mm"]
        for preset in (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
            assert np.any(np.isclose(rains, preset, atol=0.01)), f"Missing preset {preset} mm"
        dense_count = int(np.sum((rains >= 100.0) & (rains <= 300.0)))
        assert dense_count >= 600


def test_deterministic_generation_pairing_and_no_split_leakage() -> None:
    res1 = generate_navapur_dataset(n_pairs=30, seed=4242, dry_run=True)
    res2 = generate_navapur_dataset(n_pairs=30, seed=4242, dry_run=True)

    assert res1["dry_run"] is True
    assert np.array_equal(res1["X"], res2["X"])
    assert np.array_equal(res1["y"], res2["y"])
    assert np.array_equal(res1["group_ids"], res2["group_ids"])
    assert np.array_equal(res1["train_idx"], res2["train_idx"])
    assert np.array_equal(res1["val_idx"], res2["val_idx"])
    assert np.array_equal(res1["test_idx"], res2["test_idx"])

    X = res1["X"]
    y = res1["y"]
    assert X.shape == (60, 11, 15, 15)
    assert X.dtype == np.float32
    assert y.shape == (60, 15, 15)
    assert y.dtype == np.float32
    assert np.all(X[:, 5] == 0.0)
    assert float(X.min()) >= 0.0 and float(X.max()) <= 1.0
    assert float(y.min()) >= 0.0

    # Verify both empty and park retention ponds appear across pilot records
    meta = json.loads(DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8"))
    pond_recs = [r for r in meta["records"] if r["intervention_category"] == "build_retention_pond"]
    assert len(pond_recs) == 100
    assert meta["variant_counts"]["canonical"] > 0
    assert meta["variant_counts"]["drain_clog_variant"] > 0


def test_validator_rejects_corrupted_npz(tmp_path) -> None:
    npz_copy = tmp_path / "bad.npz"
    json_copy = tmp_path / "bad.json"
    npz_copy.write_bytes(DEFAULT_OUTPUT_NPZ.read_bytes())
    json_copy.write_bytes(DEFAULT_OUTPUT_JSON.read_bytes())

    # Flip one byte / overwrite channel 5
    with np.load(npz_copy) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["X"][0, 5, 0, 0] = 1.0
    np.savez_compressed(npz_copy, **arrays)

    # First rejects SHA mismatch, then after updating SHA rejects channel 5 != 0
    with pytest.raises(ValueError, match="SHA-256"):
        validate_navapur_dataset(npz_copy, json_copy)

    import hashlib
    meta = json.loads(json_copy.read_text(encoding="utf-8"))
    meta["npz_sha256"] = hashlib.sha256(npz_copy.read_bytes()).hexdigest()
    json_copy.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="channel 5"):
        validate_navapur_dataset(npz_copy, json_copy)

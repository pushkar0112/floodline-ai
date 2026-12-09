"""Full evaluation of an expanded checkpoint.

    python -m expanded.evaluate --checkpoint models/expanded/final_best.pth --tag final

Subsets reported separately (all from the held-out test partition, touched only
here - never during training or architecture selection):
  * expanded_test        - all 15,000 held-out scenarios
  * test_unseen          - unseen terrain families AND unseen city layouts
  * test_terrain_only    - unseen terrain, seen layouts
  * test_city_only       - unseen layouts, seen terrain
  * severe / extreme     - heavy synthetic rainfall bands
  * near_threshold       - scenarios designed to sit at the flood decision edge
  * multi_intervention   - two or more simultaneous interventions
  * historical_reanalysis- verified historical rainfall windows

Baselines (fitted on TRAINING rows only): uniform depth, rainfall-only linear
regression, and a multi-feature linear regression. The deployed V1 model is run
on the same rows (its 10 channels are a prefix of the 12-channel contract).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import models
from .dataset import ROOT, collect_index, gather, _shard_meta
from .generate import SHARD_SIZE, shard_files
from .metrics import full_metrics, land_mask

RESULTS = ROOT / "results" / "expanded"
CHECKPOINTS = ROOT / "models" / "expanded"


# --------------------------------------------------------------------------- #
# subset selection
# --------------------------------------------------------------------------- #
def _all_entries() -> list[tuple[int, int, dict]]:
    """Every generated row with a compact metadata record."""
    rows = []
    index = 0
    while True:
        _, _, meta_path = shard_files(index)
        if not meta_path.exists():
            break
        meta = _shard_meta(index)
        keys = ["partition", "split", "band", "n_interventions", "terrain", "city"]
        for offset in range(len(meta["partition"])):
            rows.append((index, offset, {key: meta[key][offset] for key in keys}))
        index += 1
    return rows


def select(rows, partition=None, subpopulation=None, band=None,
           min_interventions=None):
    chosen = []
    for shard_index, offset, meta in rows:
        if partition is not None and str(meta["partition"]) != partition:
            continue
        if subpopulation is not None and str(meta["split"]) != subpopulation:
            continue
        if band is not None and str(meta["band"]) != band:
            continue
        if min_interventions is not None and int(meta["n_interventions"]) < min_interventions:
            continue
        chosen.append((shard_index, offset))
    return chosen


@torch.no_grad()
def predict(model, entries, batch_size: int = 128):
    from .dataset import iter_batches

    model.eval()
    features_all, target_all, prediction_all = [], [], []
    for features, target in iter_batches(entries, batch_size=batch_size,
                                         shuffle=False):
        prediction_all.append(model(features).numpy())
        target_all.append(target.numpy())
        features_all.append(features.numpy())
    features = np.concatenate(features_all)
    prediction = np.concatenate(prediction_all)[:, 0]
    target = np.concatenate(target_all)[:, 0]
    return prediction, target, features


def measure_latency(model, repeats: int = 60) -> dict:
    model.eval()
    sample = torch.zeros(1, 12, 15, 15)
    with torch.no_grad():
        for _ in range(5):
            model(sample)
        timings = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(sample)
            timings.append((time.perf_counter() - started) * 1000)
        batch = torch.zeros(32, 12, 15, 15)
        model(batch)
        started = time.perf_counter()
        for _ in range(20):
            model(batch)
        batch_ms = (time.perf_counter() - started) / 20 * 1000
    return {
        "single_sample_median_ms": float(np.median(timings)),
        "single_sample_p95_ms": float(np.percentile(timings, 95)),
        "batch32_ms": float(batch_ms),
        "batch32_samples_per_second": float(32 / batch_ms * 1000),
        "threads": int(torch.get_num_threads()),
    }


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
def fit_baselines(train_entries, limit: int = 4000, cells: int = 300_000) -> dict:
    x, y = gather(train_entries, limit=limit)
    count = len(x)
    land = land_mask(x).reshape(count, -1)
    rng = np.random.default_rng(0)

    # Select land cells only, keeping the sample index so per-sample channels
    # (rainfall) and per-cell channels can both be gathered correctly.
    samples, cells_index = np.nonzero(land)
    pick = rng.choice(len(samples), size=min(cells, len(samples)), replace=False)
    samples, cells_index = samples[pick], cells_index[pick]

    flat_target = y.reshape(count, -1)
    target = flat_target[samples, cells_index]

    def channel(number: int) -> np.ndarray:
        return x[:, number].reshape(count, -1)[samples, cells_index]

    features = {
        "rain": channel(9) * 1000.0,
        "impervious": 1.0 - channel(10),
        "capacity": 1.0 - channel(1),
        "blockage": channel(2),
        "elevation": channel(0),
        "house": channel(7),
        "antecedent": channel(11),
    }
    design_full = np.column_stack([
        features["rain"], features["impervious"], features["capacity"],
        features["blockage"], features["elevation"], features["house"],
        features["antecedent"],
    ])
    design_rain = features["rain"].reshape(-1, 1)

    uniform = float(target.mean())
    rain_coefficients, *_ = np.linalg.lstsq(design_rain, target, rcond=None)
    full_coefficients, *_ = np.linalg.lstsq(design_full, target, rcond=None)
    return {
        "uniform_value_m": uniform,
        "rain_coefficients": rain_coefficients.tolist(),
        "full_coefficients": full_coefficients.tolist(),
        "fit_rows": int(limit),
        "fit_cells": int(len(samples)),
    }


def apply_baseline(name: str, baseline: dict, x: np.ndarray) -> np.ndarray:
    land = land_mask(x)
    if name == "uniform_mean":
        prediction = np.full((len(x), 15, 15), baseline["uniform_value_m"], np.float32)
    elif name == "rainfall_linear":
        rain = x[:, 9] * 1000.0
        prediction = rain * baseline["rain_coefficients"][0]
    elif name == "multi_feature_linear":
        design = np.stack([
            x[:, 9] * 1000.0,
            1.0 - x[:, 10],
            1.0 - x[:, 1],
            x[:, 2],
            x[:, 0],
            x[:, 7],
            x[:, 11],
        ], axis=1)
        prediction = (design * np.array(baseline["full_coefficients"]).reshape(1, -1, 1, 1)).sum(1)
    else:
        raise KeyError(name)
    return np.clip(prediction, 0.0, None) * land


# --------------------------------------------------------------------------- #
# V1 artefacts
# --------------------------------------------------------------------------- #
def show(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def load_v1_model():
    import importlib.util
    spec = importlib.util.spec_from_file_location("v1_flood_cnn",
                                                  ROOT / "ai" / "flood_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.FloodCNN()
    state = torch.load(ROOT / "models" / "flood_cnn_best.pth", map_location="cpu",
                       weights_only=False)
    if isinstance(state, dict) and "model" in state and "arch" not in state:
        state = state["model"]
    state = {key.replace("module.", ""): value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, module


def v1_compat_tensors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x10, x12, y) for the original 750-sample V1 test split.

    The V1 export stores interventions whose flags cannot be reconstructed from
    ``city_seed`` alone (their placement used a separate RNG stream), so the
    stored 10 channels are used verbatim. Channel 10 (permeability) is rebuilt
    from the same deterministic city generator; retention ponds are the only
    intervention that changes permeability (+0.4, capped at 1.0), and that is
    applied exactly. Channel 11 (antecedent depth) is zero because V1 always
    started from a dry city.
    """
    from game.city_map import CityMap

    data = np.load(ROOT / "data" / "flood_dataset.npz", allow_pickle=False)
    index = data["test_idx"]
    x10 = np.asarray(data["X"][index], dtype=np.float32)
    y = np.asarray(data["y"][index], dtype=np.float32)
    seeds = data["city_seed"][index]

    permeability = np.zeros((len(x10), 15, 15), dtype=np.float32)
    for position in range(len(x10)):
        grid = CityMap(seed=int(seeds[position])).export_grid()
        for row in grid:
            for tile in row:
                permeability[position, tile["y"], tile["x"]] = tile["surface_permeability"]

    pond = x10[:, 3]
    permeability = np.minimum(1.0, permeability + 0.4 * pond)
    antecedent = np.zeros_like(permeability)
    x12 = np.concatenate([x10, permeability[:, None], antecedent[:, None]], axis=1)
    return x10, x12, y


@torch.no_grad()
def run_model(model, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(x), batch_size):
        outputs.append(model(torch.from_numpy(x[start:start + batch_size])).numpy())
    return np.concatenate(outputs)[:, 0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tag", default="final")
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--heatmaps", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    RESULTS.mkdir(parents=True, exist_ok=True)

    state = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    arch = state.get("arch")
    model = models.build(arch)
    model.load_state_dict(state["model"])
    model.eval()
    parameters = models.count_parameters(model)
    print(f"{arch} | {parameters:,} parameters | checkpoint epoch {state.get('epoch')}")

    rows = _all_entries()
    print(f"indexed {len(rows)} generated rows")

    subsets = {
        "expanded_test": select(rows, partition="test"),
        "test_unseen": select(rows, partition="test", subpopulation="test_unseen"),
        "test_terrain_only": select(rows, partition="test",
                                    subpopulation="test_terrain_only"),
        "test_city_only": select(rows, partition="test",
                                 subpopulation="test_city_only"),
        "severe_rainfall": select(rows, partition="test", band="severe"),
        "extreme_rainfall": select(rows, partition="test", band="extreme"),
        "near_threshold": select(rows, partition="test", band="near_threshold"),
        "multi_intervention": select(rows, partition="test", min_interventions=2),
        "historical_reanalysis": select(rows, partition="test",
                                        band="historical_reanalysis"),
    }

    results = {"tag": args.tag, "arch": arch, "parameters": parameters,
               "checkpoint": args.checkpoint, "subsets": {}, "baselines": {}}
    cache = {}
    for name, entries in subsets.items():
        if not entries:
            continue
        prediction, target, features = predict(model, entries)
        metrics = full_metrics(prediction, target, land_mask(features))
        metrics["rows"] = len(entries)
        results["subsets"][name] = metrics
        cache[name] = (prediction, target, features)
        print(f"{name:24s} n={len(entries):6d} MAE {metrics['mae_mm']:7.3f} mm "
              f"F1 {show(metrics['f1'])} IoU {show(metrics['iou'])} "
              f"max err {metrics['max_error_m']:.3f} m")

    # ---- baselines on the same held-out rows -----------------------------
    train_entries = collect_index("train", max_plan_rows=100_000)
    baseline = fit_baselines(train_entries)
    results["baseline_fit"] = baseline
    print(f"\nbaselines fitted on {baseline['fit_rows']} training rows "
          f"({baseline['fit_cells']:,} cells); uniform {baseline['uniform_value_m']:.4f} m")
    for name in ("uniform_mean", "rainfall_linear", "multi_feature_linear"):
        results["baselines"][name] = {}
        for subset_name in ("expanded_test", "test_unseen", "near_threshold",
                            "severe_rainfall"):
            if subset_name not in cache:
                continue
            _, target, features = cache[subset_name]
            prediction = apply_baseline(name, baseline, features)
            metrics = full_metrics(prediction, target, land_mask(features))
            metrics["rows"] = len(target)
            results["baselines"][name][subset_name] = metrics
        headline = results["baselines"][name]["expanded_test"]
        print(f"{name:22s} expanded_test F1 {show(headline['f1'])} | "
              f"MAE {headline['mae_mm']:.2f} mm")

    # ---- V1 comparison ---------------------------------------------------
    x10, x12, y_v1 = v1_compat_tensors()
    v1_model, _ = load_v1_model()
    v1_on_v1 = run_model(v1_model, x10)
    expanded_on_v1 = run_model(model, x12)
    land_v1 = land_mask(x12)
    results["v1_compatibility"] = {
        "rows": int(len(y_v1)),
        "v1_model_on_v1_test": full_metrics(v1_on_v1, y_v1, land_v1),
        "expanded_model_on_v1_test": full_metrics(expanded_on_v1, y_v1, land_v1),
    }

    # V1 model on the harder expanded rows, using its own 10-channel prefix.
    expanded_test = cache["expanded_test"]
    x_test = expanded_test[2]
    v1_on_expanded = run_model(v1_model, x_test[:, :10])
    results["v1_compatibility"]["v1_model_on_expanded_test"] = full_metrics(
        v1_on_expanded, expanded_test[1], land_mask(x_test))
    results["v1_compatibility"]["v1_model_on_expanded_test"]["rows"] = len(x_test)

    for key, metrics in results["v1_compatibility"].items():
        if isinstance(metrics, dict):
            print(f"V1 compat {key:34s} MAE {metrics['mae_mm']:7.3f} mm "
                  f"F1 {show(metrics['f1'])}")

    results["latency"] = measure_latency(model)
    results["torch"] = {
        "version": torch.__version__,
        "threads": int(torch.get_num_threads()),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
    }
    results["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    output = RESULTS / f"evaluation_{args.tag}.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {output.relative_to(ROOT)}")
    print(f"latency: {results['latency']['single_sample_median_ms']:.3f} ms/city "
          f"({results['latency']['batch32_samples_per_second']:.0f} cities/s at batch 32)")

    if args.heatmaps:
        from .plots import save_heatmaps
        save_heatmaps(cache["expanded_test"], count=args.heatmaps,
                      prefix=f"heatmap_{args.tag}", arch=arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

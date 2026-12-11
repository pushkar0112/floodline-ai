"""Phase 3.5: Independent Navapur Challenge Validation & Runtime Readiness Audit.

Evaluates frozen CNN V2.2 (`ai/models/v2_2/flood_cnn_v2_2_best.pth` and
`ai/models/v2_2/flood_cnn_v2_2.onnx`) against frozen General V2.1 on an
independent, non-overlapping 480-sample (240-pair) Navapur challenge dataset.

Does NOT modify any trained checkpoints, Phase 3.2 pilot dataset, `ai/inference.py`,
or gameplay UI screens, and does NOT fabricate OpenVINO IR XML/BIN files when
OpenVINO is unavailable.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Optional
import numpy as np
import onnx
import onnxruntime as ort
import torch

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.encoding_v2_1 import CHANNELS_V2_1, SCHEMA_VERSION_V2_1, encode_city_v2_1
from ai.flood_cnn_v2_1 import FloodCNNv2_1
from ai.flood_predictor_v2_1 import FloodPredictorV2_1
from ai.inference import predict_flood_depth
from ai.training.generate_navapur_dataset import _build_navapur_base, _simulate_and_encode
from game.game_state import CityState
from game.interventions_ui import InterventionSpec, apply_tile_intervention, load_interventions_config
from simulation.flood_engine import FLOOD_THRESHOLD_M
from simulation.schema_adapter import city_state_to_reference_grid

PILOT_NPZ = Path("data/navapur_v1/navapur_dataset_pilot.npz")
PILOT_JSON = Path("data/navapur_v1/navapur_dataset_pilot.json")

GENERAL_V2_1_PTH = Path("ai/models/v2_1/flood_cnn_v2_1_best.pth")
GENERAL_V2_1_ONNX = Path("ai/models/v2_1/flood_cnn_v2_1.onnx")
GENERAL_V2_1_XML = Path("ai/models/v2_1/flood_cnn_v2_1.xml")
GENERAL_V2_1_BIN = Path("ai/models/v2_1/flood_cnn_v2_1.bin")

V2_2_PTH = Path("ai/models/v2_2/flood_cnn_v2_2_best.pth")
V2_2_ONNX = Path("ai/models/v2_2/flood_cnn_v2_2.onnx")

CHALLENGE_DIR = Path("data/navapur_v2_2_challenge")
CHALLENGE_NPZ = CHALLENGE_DIR / "navapur_challenge_dataset.npz"
CHALLENGE_JSON = CHALLENGE_DIR / "navapur_challenge_dataset.json"
DEFAULT_REPORT_JSON = Path("ai/training/runs/navapur_v2_2/challenge_validation_report.json")

SIMULATOR_VERSION = "NUMERICAL_SIMULATOR_V1"
CHALLENGE_DATASET_VERSION = "navapur-v2_2-challenge-v1"
DISTRICT_SLICES = {
    "NORTH": (0, 5),
    "CENTRAL": (5, 10),
    "SOUTH": (10, 15),
}
CHALLENGE_CATEGORIES = (
    "retention_pond_empty",
    "retention_pond_park",
    "clean_drains",
    "raise_road",
    "relocate_residents",
    "combined_multi",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rainfall_band(rainfall_mm: float) -> str:
    if rainfall_mm < 100.0:
        return "dry_or_light"
    if abs(rainfall_mm - 100.0) < 0.01:
        return "preset_100"
    if abs(rainfall_mm - 145.0) < 0.01:
        return "preset_145"
    if abs(rainfall_mm - 195.0) < 0.01:
        return "preset_195"
    if rainfall_mm <= 300.0:
        return "moderate_dense_100_300"
    if rainfall_mm <= 450.0:
        return "heavy_300_450"
    return "extreme_450_600"


def _select_challenge_intervention_plan(
    cs: CityState,
    category: str,
    specs: dict[str, InterventionSpec],
    rng: random.Random,
) -> list[tuple[int, int, str]]:
    """Choose deterministic, budget-legal interventions matching category rules."""
    if category == "retention_pond_empty":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "empty" and not t.has_retention_pond]
        if not candidates:
            raise RuntimeError("No eligible empty tiles for retention pond")
        t = rng.choice(candidates)
        return [(t.row, t.col, "build_retention_pond")]

    if category == "retention_pond_park":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "park" and not t.has_retention_pond]
        if not candidates:
            raise RuntimeError("No eligible park tiles for retention pond")
        t = rng.choice(candidates)
        return [(t.row, t.col, "build_retention_pond")]

    if category == "clean_drains":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged]
        if not candidates:
            raise RuntimeError("No clogged drains available")
        t = rng.choice(candidates)
        return [(t.row, t.col, "clean_drains")]

    if category == "raise_road":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "road" and not t.road_raised]
        if not candidates:
            raise RuntimeError("No eligible roads available")
        t = rng.choice(candidates)
        return [(t.row, t.col, "raise_road")]

    if category == "relocate_residents":
        candidates = [t for row in cs.grid for t in row if t.tile_type == "residential" and not t.residents_relocated]
        if not candidates:
            raise RuntimeError("No eligible residential tiles available")
        t = rng.choice(candidates)
        return [(t.row, t.col, "relocate_residents")]

    if category == "combined_multi":
        target_count = rng.randint(2, 6)
        all_tiles = [t for row in cs.grid for t in row if t.tile_type != "water"]
        rng.shuffle(all_tiles)
        sim_cs = deepcopy(cs)
        chosen: list[tuple[int, int, str]] = []
        iv_order = ["clean_drains", "build_retention_pond", "raise_road", "relocate_residents"]
        for _ in range(3):
            rng.shuffle(iv_order)
            for iv_id in iv_order:
                if len(chosen) >= target_count:
                    break
                spec = specs[iv_id]
                for tile in all_tiles:
                    ok, _ = apply_tile_intervention(sim_cs, tile.row, tile.col, spec)
                    if ok:
                        chosen.append((tile.row, tile.col, iv_id))
                        break
            if len(chosen) >= target_count:
                break
        return chosen

    raise ValueError(f"Unknown challenge category: {category}")


def _load_pilot_fingerprints() -> tuple[set[tuple[bytes, bytes]], set[bytes], set[float]]:
    with np.load(PILOT_NPZ) as data:
        X = data["X"]
        y = data["y"]
        rains = data["rainfall_mm"]
    xy_fps = {(X[i].tobytes(), y[i].tobytes()) for i in range(len(X))}
    x_fps = {X[i].tobytes() for i in range(len(X))}
    used_rains = {round(float(val), 2) for val in rains.tolist()}
    return xy_fps, x_fps, used_rains


def _build_rainfall_schedule_per_category(
    rng: random.Random,
    pilot_rains: set[float],
) -> list[tuple[float, bool]]:
    """Return 40 `(rainfall_mm, prefer_canonical)` slots per challenge category.

    Ensures presets at 100/145/195 mm plus dense continuous coverage across 0-600 mm.
    Canonical Navapur 100.0 mm baseline already exists in Phase 3.4 train, so canonical
    100.0 mm pairs would collide with pilot fingerprints and use legal drain-clogging
    variants; canonical 145.0 / 195.0 mm and novel continuous rainfalls have 0 pilot overlap.
    """
    def _novel_continuous(lo: float, hi: float) -> float:
        while True:
            val = round(rng.uniform(lo, hi), 2)
            if val not in pilot_rains and val not in (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
                pilot_rains.add(val)
                return val

    slots: list[tuple[float, bool]] = []
    # Presets: 4 at 100.0 (variant), 4 at 145.0 (1 canonical + 3 variant), 4 at 195.0 (1 canonical + 3 variant)
    slots.extend([(100.0, False)] * 4)
    slots.extend([(145.0, False)] * 4)
    slots.extend([(195.0, False)] * 4)
    # 4 dry / light (1 at 0.0 variant + 3 continuous)
    slots.append((0.0, False))
    for i in range(3):
        slots.append((_novel_continuous(12.0, 96.0), i == 0))
    # 10 continuous in (100, 300]
    for i in range(10):
        slots.append((_novel_continuous(102.0, 298.0), i < 4))
    # 8 in (300, 450]
    slots.append((300.0, False))
    slots.append((450.0, False))
    for i in range(6):
        slots.append((_novel_continuous(302.0, 448.0), i < 3))
    # 6 in (450, 600]
    slots.append((600.0, False))
    for i in range(5):
        slots.append((_novel_continuous(452.0, 598.0), i < 2))
    assert len(slots) == 40
    return slots


def build_challenge_dataset(
    seed: int = 99035,
    output_dir: Path = CHALLENGE_DIR,
    steps: int = 12,
    save: bool = True,
) -> dict[str, Any]:
    """Generate 240 paired (480 samples) unseen Navapur challenge scenarios."""
    rng = random.Random(seed)
    specs = {s.id: s for s in load_interventions_config()}
    pilot_xy_fps, pilot_x_fps, pilot_rains = _load_pilot_fingerprints()

    seen_xy_fps = set(pilot_xy_fps)
    seen_x_fps = set(pilot_x_fps)
    rejected_duplicates = 0

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rainfall_list: list[float] = []
    group_list: list[int] = []
    is_baseline_list: list[bool] = []
    records: list[dict[str, Any]] = []

    # Reserve two explicit canonical 145 mm and 195 mm slots across retention_pond_empty and retention_pond_park
    canonical_145_assigned = False
    canonical_195_assigned = False
    next_clog_seed = 900001
    group_id = 0

    for cat in CHALLENGE_CATEGORIES:
        slots = _build_rainfall_schedule_per_category(rng, pilot_rains)
        for slot_idx, (rain_mm, prefer_canon) in enumerate(slots):
            use_canonical = prefer_canon
            if cat == "retention_pond_empty" and abs(rain_mm - 145.0) < 0.01 and not canonical_145_assigned:
                use_canonical = True
                canonical_145_assigned = True
            elif cat == "retention_pond_park" and abs(rain_mm - 195.0) < 0.01 and not canonical_195_assigned:
                use_canonical = True
                canonical_195_assigned = True

            attempts = 0
            while True:
                attempts += 1
                if attempts > 30:
                    raise RuntimeError(f"Exceeded duplicate rejection retries for cat={cat} rain={rain_mm}")

                variant_seed = None if use_canonical else next_clog_seed
                next_clog_seed += 1
                base_cs, variant_tag, _ = _build_navapur_base(variant_seed=variant_seed, rainfall_mm=rain_mm)
                plan = _select_challenge_intervention_plan(base_cs, cat, specs, rng)
                if not plan:
                    use_canonical = False
                    continue

                prep_cs = deepcopy(base_cs)
                applied: list[dict[str, Any]] = []
                for row, col, iv_id in plan:
                    spec = specs[iv_id]
                    ok, msg = apply_tile_intervention(prep_cs, row, col, spec)
                    if not ok:
                        raise RuntimeError(f"Challenge plan generated illegal move {(row, col, iv_id)}: {msg}")
                    tile_after = prep_cs.get_tile(row, col)
                    applied.append(
                        {
                            "row": row,
                            "col": col,
                            "district_id": tile_after.district_id if tile_after else "",
                            "original_tile_type": tile_after.tile_type if tile_after else "",
                            "intervention_id": iv_id,
                            "cost_lakhs": spec.cost_lakhs,
                        }
                    )

                x_base, y_base = _simulate_and_encode(base_cs, rainfall_mm=rain_mm, steps=steps)
                x_prep, y_prep = _simulate_and_encode(prep_cs, rainfall_mm=rain_mm, steps=steps)

                fp_xy_b = (x_base.tobytes(), y_base.tobytes())
                fp_xy_p = (x_prep.tobytes(), y_prep.tobytes())
                fp_x_b = x_base.tobytes()
                fp_x_p = x_prep.tobytes()

                if (
                    fp_xy_b in seen_xy_fps
                    or fp_xy_p in seen_xy_fps
                    or fp_x_b in seen_x_fps
                    or fp_x_p in seen_x_fps
                    or fp_x_b == fp_x_p
                    if cat != "relocate_residents"
                    else (fp_xy_b in seen_xy_fps or fp_x_b in seen_x_fps)
                ):
                    rejected_duplicates += 1
                    use_canonical = False
                    continue

                # Note: relocate_residents keeps X identical by design (ch5=0); check y equality
                if cat == "relocate_residents" and not np.array_equal(y_base, y_prep):
                    raise RuntimeError("Relocation must produce 0.0 m numerical simulator change")

                seen_xy_fps.add(fp_xy_b)
                seen_x_fps.add(fp_x_b)
                if cat != "relocate_residents":
                    seen_xy_fps.add(fp_xy_p)
                    seen_x_fps.add(fp_x_p)
                break

            band = _rainfall_band(float(rain_mm))
            base_idx = len(X_list)
            prep_idx = base_idx + 1
            X_list.extend([x_base, x_prep])
            y_list.extend([y_base, y_prep])
            rainfall_list.extend([float(rain_mm), float(rain_mm)])
            group_list.extend([group_id, group_id])
            is_baseline_list.extend([True, False])

            records.append(
                {
                    "sample_index": base_idx,
                    "group_id": group_id,
                    "is_baseline": True,
                    "variant": variant_tag,
                    "rainfall_mm": float(rain_mm),
                    "rainfall_band": band,
                    "intervention_category": "baseline",
                    "paired_category": cat,
                    "interventions": [],
                    "budget_remaining_lakhs": int(base_cs.budget_lakhs),
                    "max_depth_m": round(float(y_base.max()), 5),
                }
            )
            records.append(
                {
                    "sample_index": prep_idx,
                    "group_id": group_id,
                    "is_baseline": False,
                    "variant": variant_tag,
                    "rainfall_mm": float(rain_mm),
                    "rainfall_band": band,
                    "intervention_category": cat,
                    "paired_category": cat,
                    "interventions": applied,
                    "budget_remaining_lakhs": int(prep_cs.budget_lakhs),
                    "max_depth_m": round(float(y_prep.max()), 5),
                }
            )
            group_id += 1

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.stack(y_list, axis=0).astype(np.float32)
    rainfall_arr = np.asarray(rainfall_list, dtype=np.float32)
    group_arr = np.asarray(group_list, dtype=np.int32)
    base_arr = np.asarray(is_baseline_list, dtype=bool)

    meta: dict[str, Any] = {
        "dataset_version": CHALLENGE_DATASET_VERSION,
        "schema_version": SCHEMA_VERSION_V2_1,
        "simulator_version": SIMULATOR_VERSION,
        "evaluation_only": True,
        "seed": seed,
        "sample_count": int(len(X)),
        "pair_count": int(group_id),
        "channels": list(CHANNELS_V2_1),
        "steps": steps,
        "flood_threshold_m": FLOOD_THRESHOLD_M,
        "duplicate_audit": {
            "rejected_candidates": rejected_duplicates,
            "overlap_with_phase34_xy_fingerprints": len(
                {(X[i].tobytes(), y[i].tobytes()) for i in range(len(X))} & pilot_xy_fps
            ),
            "overlap_with_phase34_x_fingerprints": len({X[i].tobytes() for i in range(len(X))} & pilot_x_fps),
            "canonical_100mm_note": (
                "Canonical Navapur baseline at 100.0 mm already appears 36 times in Phase 3.4 train, "
                "so deduplicated challenge 100.0 mm pairs use unseen drain-clogging states; canonical "
                "100/145/195 mm baselines and interventions are also audited separately in canonical_preset_probe."
            ),
        },
        "category_counts": dict(sorted(Counter(r["intervention_category"] for r in records).items())),
        "variant_counts": dict(
            sorted(Counter("canonical" if r["variant"] == "canonical" else "drain_clog_variant" for r in records).items())
        ),
        "band_counts": dict(sorted(Counter(r["rainfall_band"] for r in records).items())),
        "records": records,
    }

    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = output_dir / CHALLENGE_NPZ.name
        json_path = output_dir / CHALLENGE_JSON.name
        np.savez_compressed(
            npz_path,
            X=X,
            y=y,
            rainfall_mm=rainfall_arr,
            group_ids=group_arr,
            is_baseline=base_arr,
        )
        meta["npz_sha256"] = sha256_file(npz_path)
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "X": X,
        "y": y,
        "rainfall_mm": rainfall_arr,
        "group_ids": group_arr,
        "is_baseline": base_arr,
        "meta": meta,
    }


def _calc_classification(pred_vals: np.ndarray, true_vals: np.ndarray, thresh: float = FLOOD_THRESHOLD_M) -> dict[str, Any]:
    p = pred_vals >= thresh
    s = true_vals >= thresh
    tp = int(np.logical_and(p, s).sum())
    fp = int(np.logical_and(p, ~s).sum())
    fn = int(np.logical_and(~p, s).sum())
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if (tp + fn) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4),
    }


@torch.no_grad()
def _run_pytorch_predictions(
    model: FloodCNNv2_1,
    X: np.ndarray,
    rainfall_mm: np.ndarray,
    warmup_iters: int = 10,
    timed_iters: int = 100,
) -> tuple[np.ndarray, dict[str, Any]]:
    model.eval()
    t0 = time.perf_counter()
    preds: list[np.ndarray] = []
    for start in range(0, len(X), 64):
        xb = torch.from_numpy(X[start : start + 64])
        preds.append(model(xb).squeeze(1).cpu().numpy().astype(np.float32))
    batch_ms = (time.perf_counter() - t0) * 1000.0
    arr = np.concatenate(preds, axis=0)
    arr[rainfall_mm == 0.0] = 0.0

    xb1 = torch.from_numpy(X[0:1])
    for _ in range(warmup_iters):
        _ = model(xb1)
    latencies: list[float] = []
    for i in range(timed_iters):
        sample = torch.from_numpy(X[i % len(X) : (i % len(X)) + 1])
        s0 = time.perf_counter()
        _ = model(sample)
        latencies.append((time.perf_counter() - s0) * 1000.0)

    return arr, {
        "batch_total_ms": round(batch_ms, 2),
        "single_mean_ms": round(float(np.mean(latencies)), 4),
        "single_p50_ms": round(float(np.percentile(latencies, 50)), 4),
        "single_p95_ms": round(float(np.percentile(latencies, 95)), 4),
    }


def _run_onnx_predictions(
    onnx_path: Path,
    X: np.ndarray,
    rainfall_mm: np.ndarray,
    warmup_iters: int = 10,
    timed_iters: int = 100,
) -> tuple[np.ndarray, dict[str, Any]]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    outs: list[np.ndarray] = []
    for i in range(len(X)):
        out = sess.run(None, {iname: np.ascontiguousarray(X[i : i + 1])})[0][0, 0].astype(np.float32)
        if rainfall_mm[i] == 0.0:
            out.fill(0.0)
        outs.append(out)
    batch_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup_iters):
        _ = sess.run(None, {iname: np.ascontiguousarray(X[0:1])})
    latencies: list[float] = []
    for i in range(timed_iters):
        inp = np.ascontiguousarray(X[i % len(X) : (i % len(X)) + 1])
        s0 = time.perf_counter()
        _ = sess.run(None, {iname: inp})
        latencies.append((time.perf_counter() - s0) * 1000.0)

    return np.stack(outs, axis=0), {
        "batch_total_ms": round(batch_ms, 2),
        "single_mean_ms": round(float(np.mean(latencies)), 4),
        "single_p50_ms": round(float(np.percentile(latencies, 50)), 4),
        "single_p95_ms": round(float(np.percentile(latencies, 95)), 4),
    }


def evaluate_predictions_on_challenge(
    preds: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    rainfall_mm: np.ndarray,
    group_ids: np.ndarray,
    is_baseline: np.ndarray,
    records: list[dict[str, Any]],
    timing: dict[str, Any],
) -> dict[str, Any]:
    """Compute comprehensive challenge metrics for one frozen model."""
    land_mask = X[:, 6] < 0.5
    diff = preds - y
    land_diff = diff[land_mask]
    cls_all = _calc_classification(preds[land_mask], y[land_mask])

    by_district: dict[str, dict[str, Any]] = {}
    for did, (r0, r1) in DISTRICT_SLICES.items():
        dl = land_mask[:, r0:r1, :]
        dd = diff[:, r0:r1, :][dl]
        by_district[did] = {
            "mae_mm": round(float(np.abs(dd).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((dd ** 2).mean())) * 1000.0, 2),
            "bias_mm": round(float(dd.mean()) * 1000.0, 2),
        }
    d_maes = [v["mae_mm"] for v in by_district.values()]

    water_2d = X[0, 6] >= 0.5
    adj_mask = np.zeros((15, 15), dtype=bool)
    for r in range(15):
        for c in range(15):
            if not water_2d[r, c] and any(
                0 <= r + dr < 15 and 0 <= c + dc < 15 and water_2d[r + dr, c + dc]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            ):
                adj_mask[r, c] = True
    adj_diff = diff[:, adj_mask]

    by_band: dict[str, dict[str, Any]] = {}
    for band in sorted({r["rainfall_band"] for r in records}):
        loc = np.array([i for i, r in enumerate(records) if r["rainfall_band"] == band], dtype=np.int64)
        blm = land_mask[loc]
        bd = diff[loc][blm]
        by_band[band] = {
            "samples": int(len(loc)),
            "mae_mm": round(float(np.abs(bd).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((bd ** 2).mean())) * 1000.0, 2),
            "bias_mm": round(float(bd.mean()) * 1000.0, 2),
            **_calc_classification(preds[loc][blm], y[loc][blm]),
        }

    # Low rainfall & presets detail
    low_rainfall_detail: dict[str, Any] = {}
    low_loc = np.where((rainfall_mm > 0.0) & (rainfall_mm <= 200.0))[0]
    lm_low = land_mask[low_loc]
    low_rainfall_detail["all_gt0_le200mm"] = {
        "samples": int(len(low_loc)),
        "mae_mm": round(float(np.abs(diff[low_loc][lm_low]).mean()) * 1000.0, 2),
        "max_pred_m": round(float(preds[low_loc][lm_low].max()), 4),
        "max_sim_m": round(float(y[low_loc][lm_low].max()), 4),
        "sim_flooded_cells": int((y[low_loc][lm_low] >= FLOOD_THRESHOLD_M).sum()),
        "pred_flooded_cells": int((preds[low_loc][lm_low] >= FLOOD_THRESHOLD_M).sum()),
        **_calc_classification(preds[low_loc][lm_low], y[low_loc][lm_low]),
    }
    for preset in (100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
        ploc = np.where(np.isclose(rainfall_mm, preset, atol=0.01))[0]
        if len(ploc) == 0:
            continue
        plm = land_mask[ploc]
        c_fp = int(np.logical_and(preds[ploc, 5:10, :] >= FLOOD_THRESHOLD_M, y[ploc, 5:10, :] < FLOOD_THRESHOLD_M).sum())
        s_fp = int(np.logical_and(preds[ploc, 10:15, :] >= FLOOD_THRESHOLD_M, y[ploc, 10:15, :] < FLOOD_THRESHOLD_M).sum())
        low_rainfall_detail[f"{int(preset)}mm"] = {
            "samples": int(len(ploc)),
            "mae_mm": round(float(np.abs(diff[ploc][plm]).mean()) * 1000.0, 2),
            "max_pred_m": round(float(preds[ploc][plm].max()), 4),
            "max_sim_m": round(float(y[ploc][plm].max()), 4),
            "sim_flooded_cells": int((y[ploc][plm] >= FLOOD_THRESHOLD_M).sum()),
            "pred_flooded_cells": int((preds[ploc][plm] >= FLOOD_THRESHOLD_M).sum()),
            "central_fp": c_fp,
            "south_fp": s_fp,
            **_calc_classification(preds[ploc][plm], y[ploc][plm]),
        }

    # Intervention pair delta metrics (local + 4-neighbor / downstream)
    pair_map: dict[int, dict[str, int]] = defaultdict(dict)
    for i in range(len(X)):
        pair_map[int(group_ids[i])]["base" if bool(is_baseline[i]) else "prep"] = i

    by_intervention: dict[str, Any] = {}
    for cat in ("baseline", *CHALLENGE_CATEGORIES):
        cloc = np.array([i for i, r in enumerate(records) if r["intervention_category"] == cat], dtype=np.int64)
        clm = land_mask[cloc]
        cd = diff[cloc][clm]
        entry: dict[str, Any] = {
            "samples": int(len(cloc)),
            "mae_mm": round(float(np.abs(cd).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((cd ** 2).mean())) * 1000.0, 2),
            **_calc_classification(preds[cloc][clm], y[cloc][clm]),
        }
        if cat in ("retention_pond_empty", "retention_pond_park", "clean_drains", "raise_road", "relocate_residents"):
            sim_local, pred_local, local_errs = [], [], []
            sim_nbr, pred_nbr, nbr_errs = [], [], []
            downhill_errs: list[float] = []
            max_reloc_diff = 0.0
            for gid, pinfo in pair_map.items():
                pb, pp = pinfo["base"], pinfo["prep"]
                rec_p = records[pp]
                if rec_p["intervention_category"] != cat:
                    continue
                iv = rec_p["interventions"][0]
                row, col = iv["row"], iv["col"]
                sd = float(y[pp, row, col] - y[pb, row, col]) * 1000.0
                pd = float(preds[pp, row, col] - preds[pb, row, col]) * 1000.0
                sim_local.append(sd)
                pred_local.append(pd)
                local_errs.append(abs(pd - sd))

                base_elev = float(X[pb, 0, row, col])
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < 15 and 0 <= nc < 15 and not water_2d[nr, nc]:
                        nsd = float(y[pp, nr, nc] - y[pb, nr, nc]) * 1000.0
                        npd = float(preds[pp, nr, nc] - preds[pb, nr, nc]) * 1000.0
                        sim_nbr.append(nsd)
                        pred_nbr.append(npd)
                        nbr_errs.append(abs(npd - nsd))
                        if float(X[pb, 0, nr, nc]) <= base_elev:
                            downhill_errs.append(abs(npd - nsd))
                if cat == "relocate_residents":
                    max_reloc_diff = max(max_reloc_diff, float(np.abs(preds[pp] - preds[pb]).max()))

            entry["paired_local_delta_mae_mm"] = round(float(np.mean(local_errs)), 2)
            entry["mean_sim_local_delta_mm"] = round(float(np.mean(sim_local)), 2)
            entry["mean_pred_local_delta_mm"] = round(float(np.mean(pred_local)), 2)
            if sim_nbr:
                entry["neighbor_mean_sim_delta_mm"] = round(float(np.mean(sim_nbr)), 2)
                entry["neighbor_mean_pred_delta_mm"] = round(float(np.mean(pred_nbr)), 2)
                entry["neighbor_delta_mae_mm"] = round(float(np.mean(nbr_errs)), 2)
            if cat == "raise_road" and downhill_errs:
                entry["downstream_spillover_delta_mae_mm"] = round(float(np.mean(downhill_errs)), 2)
            if cat == "relocate_residents":
                entry["max_relocation_pred_diff_m"] = max_reloc_diff
        by_intervention[cat] = entry

    return {
        "samples": int(len(X)),
        "mae_mm": round(float(np.abs(land_diff).mean()) * 1000.0, 2),
        "rmse_mm": round(float(np.sqrt((land_diff ** 2).mean())) * 1000.0, 2),
        "max_abs_err_mm": round(float(np.abs(land_diff).max()) * 1000.0, 2),
        "bias_mm": round(float(land_diff.mean()) * 1000.0, 2),
        **cls_all,
        "by_district": by_district,
        "district_mae_spread_mm": round(max(d_maes) - min(d_maes), 2),
        "water_channel_boundary": {
            "mae_mm": round(float(np.abs(adj_diff).mean()) * 1000.0, 2),
            "bias_mm": round(float(adj_diff.mean()) * 1000.0, 2),
        },
        "by_rainfall_band": by_band,
        "low_rainfall_and_presets": low_rainfall_detail,
        "by_intervention": by_intervention,
        "timing": timing,
    }


def run_canonical_preset_probe(
    model_v21: FloodCNNv2_1,
    model_v22: FloodCNNv2_1,
) -> dict[str, Any]:
    """Evaluate exact canonical Navapur baselines + single interventions at 100, 145, 195 mm."""
    specs = {s.id: s for s in load_interventions_config()}
    results: dict[str, Any] = {}
    for rain in (100.0, 145.0, 195.0):
        base_cs, _, _ = _build_navapur_base(variant_seed=None, rainfall_mm=rain)
        cases: list[tuple[str, CityState]] = [("canonical_baseline", base_cs)]

        empty_tile = next(t for row in base_cs.grid for t in row if t.tile_type == "empty")
        park_tile = next(t for row in base_cs.grid for t in row if t.tile_type == "park")
        clog_tile = next(t for row in base_cs.grid for t in row if t.tile_type == "drainage" and t.drain_clogged)
        road_tile = next(t for row in base_cs.grid for t in row if t.tile_type == "road")
        res_tile = next(t for row in base_cs.grid for t in row if t.tile_type == "residential")

        for label, tile, iv_id in (
            ("retention_pond_empty", empty_tile, "build_retention_pond"),
            ("retention_pond_park", park_tile, "build_retention_pond"),
            ("clean_drains", clog_tile, "clean_drains"),
            ("raise_road", road_tile, "raise_road"),
            ("relocate_residents", res_tile, "relocate_residents"),
        ):
            cs_copy = deepcopy(base_cs)
            ok, msg = apply_tile_intervention(cs_copy, tile.row, tile.col, specs[iv_id])
            if not ok:
                raise RuntimeError(msg)
            cases.append((label, cs_copy))

        case_summaries: list[dict[str, Any]] = []
        for label, cs_case in cases:
            x, y = _simulate_and_encode(cs_case, rainfall_mm=rain, steps=12)
            lm = x[6] < 0.5
            with torch.no_grad():
                xt = torch.from_numpy(x[None, ...])
                p21 = model_v21(xt).squeeze().cpu().numpy()
                p22 = model_v22(xt).squeeze().cpu().numpy()
            case_summaries.append(
                {
                    "case": label,
                    "sim_flooded_cells": int((y[lm] >= FLOOD_THRESHOLD_M).sum()),
                    "sim_max_m": round(float(y[lm].max()), 4),
                    "v2_1_mae_mm": round(float(np.abs((p21 - y)[lm]).mean()) * 1000.0, 2),
                    "v2_1_pred_flooded_cells": int((p21[lm] >= FLOOD_THRESHOLD_M).sum()),
                    "v2_1_fp": int(np.logical_and(p21[lm] >= FLOOD_THRESHOLD_M, y[lm] < FLOOD_THRESHOLD_M).sum()),
                    "v2_1_max_m": round(float(p21[lm].max()), 4),
                    "v2_2_mae_mm": round(float(np.abs((p22 - y)[lm]).mean()) * 1000.0, 2),
                    "v2_2_pred_flooded_cells": int((p22[lm] >= FLOOD_THRESHOLD_M).sum()),
                    "v2_2_fp": int(np.logical_and(p22[lm] >= FLOOD_THRESHOLD_M, y[lm] < FLOOD_THRESHOLD_M).sum()),
                    "v2_2_max_m": round(float(p22[lm].max()), 4),
                }
            )
        results[f"{int(rain)}mm"] = case_summaries
    return results


def verify_runtime_and_failure_handling() -> dict[str, Any]:
    """Check OpenVINO availability and explicit failure/fallback behavior without inventing artifacts."""
    openvino_available = importlib.util.find_spec("openvino") is not None
    checks: dict[str, Any] = {
        "openvino_installed_in_venv": openvino_available,
        "v2_2_ir_xml_exists": V2_2_PTH.with_name("flood_cnn_v2_2.xml").exists(),
        "v2_2_ir_bin_exists": V2_2_PTH.with_name("flood_cnn_v2_2.bin").exists(),
        "openvino_ir_status": (
            "PENDING_OPENVINO_RUNTIME_AND_INTEL_HARDWARE"
            if not openvino_available
            else "OPENVINO_INSTALLED"
        ),
    }

    # 1. Missing model raises FileNotFoundError in FloodPredictorV2_1
    try:
        FloodPredictorV2_1(model_path="ai/models/v2_2/does_not_exist.onnx", backend="onnx")
        missing_onnx_raised = False
    except FileNotFoundError:
        missing_onnx_raised = True
    checks["missing_onnx_raises_file_not_found"] = missing_onnx_raised

    # 2. Unsupported backend raises ValueError
    try:
        FloodPredictorV2_1(model_path=V2_2_ONNX, backend="invalid_backend")
        bad_backend_raised = False
    except ValueError:
        bad_backend_raised = True
    checks["unsupported_backend_raises_value_error"] = bad_backend_raised

    # 3. Corrupted ONNX file rejected cleanly
    corrupt_rejected = False
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_onnx = Path(tmpdir) / "corrupt.onnx"
        bad_onnx.write_bytes(b"NOT_A_VALID_ONNX_MODEL")
        try:
            FloodPredictorV2_1(model_path=bad_onnx, backend="onnx")
        except Exception as exc:
            corrupt_rejected = True
            checks["corrupt_onnx_error_type"] = type(exc).__name__
    checks["corrupt_onnx_rejected_cleanly"] = corrupt_rejected

    # 4. Production `predict_flood_depth` gracefully falls back to DEMO_PLACEHOLDER when model missing
    cs = CityState()
    prod_res = predict_flood_depth(cs, cs.rainfall_mm, model_path="ai/models/does_not_exist.xml")
    checks["production_missing_model_demo_fallback"] = bool(
        prod_res.get("is_demo") is True and prod_res.get("source") == "DEMO_PLACEHOLDER"
    )
    return checks


def run_phase_3_5_validation(
    seed: int = 99035,
    report_path: Path = DEFAULT_REPORT_JSON,
) -> dict[str, Any]:
    """Execute full Phase 3.5 verification suite and save challenge report JSON."""
    # 1. Artifact checksums & model verification
    model_v21 = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    model_v21.load_state_dict(torch.load(GENERAL_V2_1_PTH, map_location="cpu", weights_only=True))
    model_v21.eval()

    model_v22 = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    model_v22.load_state_dict(torch.load(V2_2_PTH, map_location="cpu", weights_only=True))
    model_v22.eval()

    onnx.checker.check_model(onnx.load(str(V2_2_ONNX)))

    artifact_verification = {
        "v2_2_param_count": sum(p.numel() for p in model_v22.parameters()),
        "v2_1_param_count": sum(p.numel() for p in model_v21.parameters()),
        "checksums": {
            "v2_2_pth_sha256": sha256_file(V2_2_PTH),
            "v2_2_onnx_sha256": sha256_file(V2_2_ONNX),
            "v2_1_pth_sha256": sha256_file(GENERAL_V2_1_PTH),
            "v2_1_onnx_sha256": sha256_file(GENERAL_V2_1_ONNX),
            "v2_1_xml_sha256": sha256_file(GENERAL_V2_1_XML),
            "v2_1_bin_sha256": sha256_file(GENERAL_V2_1_BIN),
        },
        "onnx_checker_passed": True,
    }

    # 2. Generate independent challenge dataset
    challenge = build_challenge_dataset(seed=seed, output_dir=CHALLENGE_DIR, steps=12, save=True)
    X = challenge["X"]
    y = challenge["y"]
    rains = challenge["rainfall_mm"]
    gids = challenge["group_ids"]
    is_base = challenge["is_baseline"]
    records = challenge["meta"]["records"]

    # Contract & determinism checks over all 480 challenge samples
    preds_v21_pt, time_v21_pt = _run_pytorch_predictions(model_v21, X, rains)
    preds_v22_pt_a, time_v22_pt = _run_pytorch_predictions(model_v22, X, rains)
    preds_v22_pt_b, _ = _run_pytorch_predictions(model_v22, X, rains)
    preds_v22_onnx, time_v22_onnx = _run_onnx_predictions(V2_2_ONNX, X, rains)

    water_mask = X[:, 6] >= 0.5
    artifact_verification["contract_checks"] = {
        "input_shape": list(X.shape),
        "input_dtype": str(X.dtype),
        "output_shape": list(preds_v22_pt_a.shape),
        "channel_5_all_zero": bool(np.all(X[:, 5] == 0.0)),
        "v2_2_deterministic_max_diff_m": float(np.abs(preds_v22_pt_a - preds_v22_pt_b).max()),
        "v2_2_pt_all_finite": bool(np.all(np.isfinite(preds_v22_pt_a))),
        "v2_2_pt_nonnegative": bool(np.all(preds_v22_pt_a >= 0.0)),
        "v2_2_pt_water_zero": bool(np.all(preds_v22_pt_a[water_mask] == 0.0)),
        "v2_2_onnx_all_finite": bool(np.all(np.isfinite(preds_v22_onnx))),
        "v2_2_onnx_nonnegative": bool(np.all(preds_v22_onnx >= 0.0)),
        "v2_2_onnx_water_zero": bool(np.all(preds_v22_onnx[water_mask] == 0.0)),
        "pytorch_vs_onnx_max_abs_diff_m": float(np.abs(preds_v22_pt_a - preds_v22_onnx).max()),
        "pytorch_vs_onnx_mean_abs_diff_m": float(np.abs(preds_v22_pt_a - preds_v22_onnx).mean()),
    }

    # 3 & 4. Full evaluations + critical probe
    eval_v21_pt = evaluate_predictions_on_challenge(preds_v21_pt, X, y, rains, gids, is_base, records, time_v21_pt)
    eval_v22_pt = evaluate_predictions_on_challenge(preds_v22_pt_a, X, y, rains, gids, is_base, records, time_v22_pt)
    eval_v22_onnx = evaluate_predictions_on_challenge(preds_v22_onnx, X, y, rains, gids, is_base, records, time_v22_onnx)
    canonical_probe = run_canonical_preset_probe(model_v21, model_v22)
    runtime_checks = verify_runtime_and_failure_handling()

    payload = {
        "phase": "3.5_independent_validation",
        "artifact_verification": artifact_verification,
        "challenge_dataset": {
            key: val for key, val in challenge["meta"].items() if key != "records"
        },
        "comparison": {
            "general_v2_1_pytorch": eval_v21_pt,
            "v2_2_pytorch": eval_v22_pt,
            "v2_2_onnx": eval_v22_onnx,
        },
        "canonical_preset_probe": canonical_probe,
        "runtime_and_failure_checks": runtime_checks,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3.5 independent Navapur challenge validation.")
    parser.add_argument("--seed", type=int, default=99035)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = parser.parse_args()
    summary = run_phase_3_5_validation(seed=args.seed, report_path=args.report_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

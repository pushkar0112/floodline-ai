"""Phase 3.4: Leakage-aware fine-tuning & evaluation of CNN V2.2 on Navapur.

Builds a deterministic, connected-component leakage-aware split manifest over
`data/navapur_v1/navapur_dataset_pilot.npz` (without modifying the pilot dataset
or General V2.1 artifacts), fine-tunes from the verified General V2.1 checkpoint
across two controlled experiments:
  - Experiment A: Equal sample weighting (1.0x all training samples)
  - Experiment B: Canonical Navapur weighting (2.25x canonical, 1.0x variants, normalized)

Selects the winning checkpoint strictly from validation metrics (prioritizing low-
rainfall false-positive suppression, overall MAE/RMSE, district balance, intervention
fidelity, and relocation invariance), then performs a single final held-out test
evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.encoding_v2_1 import CHANNELS_V2_1
from ai.flood_cnn_v2_1 import FloodCNNv2_1
from simulation.flood_engine import FLOOD_THRESHOLD_M

PILOT_NPZ = Path("data/navapur_v1/navapur_dataset_pilot.npz")
PILOT_JSON = Path("data/navapur_v1/navapur_dataset_pilot.json")
GENERAL_V2_1_PTH = Path("ai/models/v2_1/flood_cnn_v2_1_best.pth")

DEFAULT_RUN_DIR = Path("ai/training/runs/navapur_v2_2")
DEFAULT_MODELS_V2_2_DIR = Path("ai/models/v2_2")

DISTRICT_SLICES = {
    "NORTH": (0, 5),
    "CENTRAL": (5, 10),
    "SOUTH": (10, 15),
}


@dataclass(frozen=True)
class FineTuneConfig:
    init_checkpoint: str = str(GENERAL_V2_1_PTH)
    learning_rate: float = 2.5e-5
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 80
    early_stopping_patience: int = 15
    canonical_weight: float = 2.25
    variant_weight: float = 1.0
    seed: int = 42


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_leakage_aware_split_manifest(
    X: np.ndarray,
    y: np.ndarray,
    rainfall_mm: np.ndarray,
    group_ids: np.ndarray,
    is_baseline: np.ndarray,
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Group exact duplicate `(X, y)` fingerprints + pairs into atomic split components."""
    n_groups = int(group_ids.max()) + 1
    parent = list(range(n_groups))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    fp_first_group: dict[tuple[bytes, bytes], int] = {}
    for i in range(len(X)):
        fp = (X[i].tobytes(), y[i].tobytes())
        g = int(group_ids[i])
        if fp in fp_first_group:
            union(g, fp_first_group[fp])
        else:
            fp_first_group[fp] = g

    components_map: dict[int, list[int]] = defaultdict(list)
    for g in range(n_groups):
        components_map[find(g)].append(g)

    group_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, g in enumerate(group_ids.tolist()):
        group_to_indices[int(g)].append(idx)

    # Separate multi-group canonical-baseline components from 1-group components
    multi_comps: list[tuple[int, list[int]]] = []
    singleton_comps: list[tuple[int, list[int]]] = []
    for root, g_list in sorted(components_map.items()):
        if len(g_list) > 1:
            multi_comps.append((root, g_list))
        else:
            singleton_comps.append((root, g_list))

    # Deterministic greedy allocation of large components keeping train (~70%), val (~15%), test (~15%)
    comp_split: dict[int, str] = {}
    split_group_counts = {"train": 0, "val": 0, "test": 0}
    target_groups = {"train": round(n_groups * 0.70), "val": round(n_groups * 0.15), "test": n_groups - round(n_groups * 0.70) - round(n_groups * 0.15)}

    # Sort multi-group components largest first: place large monolithic preset cohorts (100/600/0mm) in train,
    # while keeping smaller non-monolithic multi-group cohorts (300/450mm) in val/test if room permits.
    for root, g_list in sorted(multi_comps, key=lambda kv: -len(kv[1])):
        size = len(g_list)
        if size >= 15:
            chosen_sp = "train"
        else:
            # Prefer val or test with largest remaining headroom >= size
            if split_group_counts["val"] <= split_group_counts["test"] and split_group_counts["val"] + size <= target_groups["val"]:
                chosen_sp = "val"
            elif split_group_counts["test"] + size <= target_groups["test"]:
                chosen_sp = "test"
            else:
                chosen_sp = "train"
        comp_split[root] = chosen_sp
        split_group_counts[chosen_sp] += size

    # Stratify remaining singleton components by (rainfall_band, intervention_category)
    strata: dict[tuple[str, str], list[tuple[int, list[int]]]] = defaultdict(list)
    for root, g_list in singleton_comps:
        g = g_list[0]
        idxs = group_to_indices[g]
        prep_idx = idxs[1] if is_baseline[idxs[0]] else idxs[0]
        rec_p = records[prep_idx]
        strata[(rec_p["rainfall_band"], rec_p["intervention_category"])].append((root, g_list))

    rng = random.Random(seed)
    rem_train = max(0, target_groups["train"] - split_group_counts["train"])
    rem_val = max(0, target_groups["val"] - split_group_counts["val"])
    rem_test = max(0, target_groups["test"] - split_group_counts["test"])
    rem_total = max(1, rem_train + rem_val + rem_test)
    p_val = rem_val / rem_total
    p_test = rem_test / rem_total

    for _key, comp_list in sorted(strata.items()):
        shuffled = list(comp_list)
        rng.shuffle(shuffled)
        for root, g_list in shuffled:
            deficits = {
                "train": target_groups["train"] - split_group_counts["train"],
                "val": target_groups["val"] - split_group_counts["val"],
                "test": target_groups["test"] - split_group_counts["test"],
            }
            # Respect global quotas while sampling cleanly around remaining proportions
            r = rng.random()
            if r < p_val and deficits["val"] > 0:
                sp = "val"
            elif r < p_val + p_test and deficits["test"] > 0:
                sp = "test"
            elif deficits["train"] > 0:
                sp = "train"
            else:
                sp = max(deficits, key=lambda k: deficits[k])
            comp_split[root] = sp
            split_group_counts[sp] += 1

    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for root, g_list in components_map.items():
        sp = comp_split[root]
        for g in g_list:
            split_indices[sp].extend(sorted(group_to_indices[g]))

    for sp in split_indices:
        split_indices[sp].sort()

    # Strict zero-cross-split duplicate fingerprint & group assertion
    fp_sets: dict[str, set[tuple[bytes, bytes]]] = {}
    grp_sets: dict[str, set[int]] = {}
    for sp, idxs in split_indices.items():
        fp_sets[sp] = {(X[i].tobytes(), y[i].tobytes()) for i in idxs}
        grp_sets[sp] = {int(group_ids[i]) for i in idxs}
    assert not (fp_sets["train"] & fp_sets["val"])
    assert not (fp_sets["train"] & fp_sets["test"])
    assert not (fp_sets["val"] & fp_sets["test"])
    assert not (grp_sets["train"] & grp_sets["val"])
    assert not (grp_sets["train"] & grp_sets["test"])
    assert not (grp_sets["val"] & grp_sets["test"])

    breakdown = {}
    for sp, idxs in split_indices.items():
        recs = [records[i] for i in idxs]
        breakdown[sp] = {
            "sample_count": len(idxs),
            "group_count": len(grp_sets[sp]),
            "component_count": sum(1 for r, s in comp_split.items() if s == sp),
            "band_counts": dict(Counter(r["rainfall_band"] for r in recs)),
            "intervention_counts": dict(Counter(r["intervention_category"] for r in recs)),
            "variant_counts": dict(Counter("canonical" if r["variant"] == "canonical" else "drain_clog_variant" for r in recs)),
            "exact_presets_present": sorted(
                {float(rainfall_mm[i]) for i in idxs if float(rainfall_mm[i]) in (0.0, 100.0, 145.0, 195.0, 300.0, 450.0, 600.0)}
            ),
        }

    return {
        "seed": seed,
        "total_samples": len(X),
        "total_groups": n_groups,
        "connected_components_count": len(components_map),
        "multi_group_components": [
            {"root": r, "groups": len(gs), "rainfall_mm": float(rainfall_mm[group_to_indices[gs[0]][0]]), "split": comp_split[r]}
            for r, gs in sorted(multi_comps, key=lambda kv: -len(kv[1]))
        ],
        "split_indices": split_indices,
        "split_breakdown": breakdown,
    }


def _masked_weighted_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    land_mask: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    elem = F.smooth_l1_loss(pred, target, reduction="none", beta=1.0)
    per_sample = (elem * land_mask).sum(dim=(1, 2, 3)) / torch.clamp(land_mask.sum(dim=(1, 2, 3)), min=1.0)
    return torch.mean(per_sample * sample_weights)


@torch.no_grad()
def predict_batch(model: nn.Module, X: np.ndarray, rainfall_mm: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32)).to(device)
        out = model(xb).squeeze(1).detach().cpu().numpy().astype(np.float32)
        preds.append(out)
    arr = np.concatenate(preds, axis=0)
    arr[rainfall_mm == 0.0] = 0.0
    return arr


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


def evaluate_model_on_indices(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    rainfall_mm: np.ndarray,
    group_ids: np.ndarray,
    is_baseline: np.ndarray,
    records: list[dict[str, Any]],
    indices: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    idxs = np.asarray(indices, dtype=np.int64)
    X_sub = X[idxs]
    y_sub = y[idxs]
    r_sub = rainfall_mm[idxs]

    t0 = time.perf_counter()
    preds_sub = predict_batch(model, X_sub, r_sub, device)
    batch_infer_ms = (time.perf_counter() - t0) * 1000.0

    # Measure batch=1 latency on first 50 samples
    one_t0 = time.perf_counter()
    with torch.no_grad():
        for j in range(min(50, len(X_sub))):
            xb1 = torch.from_numpy(X_sub[j : j + 1]).to(device)
            _ = model(xb1)
    single_ms = ((time.perf_counter() - one_t0) * 1000.0) / max(1, min(50, len(X_sub)))

    land_mask = X_sub[:, 6] < 0.5
    diff = preds_sub - y_sub
    land_diff = diff[land_mask]
    cls_overall = _calc_classification(preds_sub[land_mask], y_sub[land_mask])

    # Per-district breakdown
    by_district: dict[str, dict[str, Any]] = {}
    for did, (r0, r1) in DISTRICT_SLICES.items():
        d_land = land_mask[:, r0:r1, :]
        d_diff = diff[:, r0:r1, :][d_land]
        by_district[did] = {
            "mae_mm": round(float(np.abs(d_diff).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((d_diff ** 2).mean())) * 1000.0, 2),
            "bias_mm": round(float(d_diff.mean()) * 1000.0, 2),
        }
    dist_maes = [v["mae_mm"] for v in by_district.values()]
    district_spread_mm = round(max(dist_maes) - min(dist_maes), 2)

    # Central water-channel boundary errors
    adj_mask = np.zeros((15, 15), dtype=bool)
    water_2d = X[0, 6] >= 0.5
    for r in range(15):
        for c in range(15):
            if water_2d[r, c]:
                continue
            if any(0 <= r + dr < 15 and 0 <= c + dc < 15 and water_2d[r + dr, c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                adj_mask[r, c] = True
    adj_diff = diff[:, adj_mask]
    adj_stats = {
        "mae_mm": round(float(np.abs(adj_diff).mean()) * 1000.0, 2),
        "bias_mm": round(float(adj_diff.mean()) * 1000.0, 2),
    }

    # Per-rainfall band & low-rainfall (<200 mm and exact presets 100/145/195) diagnostics
    recs_sub = [records[int(i)] for i in idxs]
    by_band: dict[str, dict[str, Any]] = {}
    for band in sorted({r["rainfall_band"] for r in recs_sub}):
        loc = np.array([k for k, r in enumerate(recs_sub) if r["rainfall_band"] == band], dtype=np.int64)
        b_lm = land_mask[loc]
        b_diff = diff[loc][b_lm]
        b_cls = _calc_classification(preds_sub[loc][b_lm], y_sub[loc][b_lm])
        by_band[band] = {
            "samples": int(len(loc)),
            "mae_mm": round(float(np.abs(b_diff).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((b_diff ** 2).mean())) * 1000.0, 2),
            "bias_mm": round(float(b_diff.mean()) * 1000.0, 2),
            **b_cls,
        }

    low_rain_details: dict[str, Any] = {}
    low_loc = np.where((r_sub > 0.0) & (r_sub <= 200.0))[0]
    if len(low_loc) > 0:
        lm_low = land_mask[low_loc]
        low_cls = _calc_classification(preds_sub[low_loc][lm_low], y_sub[low_loc][lm_low])
        low_rain_details["all_gt0_le200mm"] = {
            "samples": int(len(low_loc)),
            "mae_mm": round(float(np.abs(diff[low_loc][lm_low]).mean()) * 1000.0, 2),
            "max_pred_m": round(float(preds_sub[low_loc][lm_low].max()), 4),
            "max_sim_m": round(float(y_sub[low_loc][lm_low].max()), 4),
            "sim_flooded_cells": int((y_sub[low_loc][lm_low] >= FLOOD_THRESHOLD_M).sum()),
            "pred_flooded_cells": int((preds_sub[low_loc][lm_low] >= FLOOD_THRESHOLD_M).sum()),
            **low_cls,
        }
    for preset in (100.0, 145.0, 195.0, 300.0, 450.0, 600.0):
        p_loc = np.where(np.isclose(r_sub, preset, atol=0.01))[0]
        if len(p_loc) == 0:
            continue
        lm_p = land_mask[p_loc]
        p_cls = _calc_classification(preds_sub[p_loc][lm_p], y_sub[p_loc][lm_p])
        c_fp = int(np.logical_and(preds_sub[p_loc, 5:10, :] >= FLOOD_THRESHOLD_M, y_sub[p_loc, 5:10, :] < FLOOD_THRESHOLD_M).sum())
        s_fp = int(np.logical_and(preds_sub[p_loc, 10:15, :] >= FLOOD_THRESHOLD_M, y_sub[p_loc, 10:15, :] < FLOOD_THRESHOLD_M).sum())
        low_rain_details[f"{int(preset)}mm"] = {
            "samples": int(len(p_loc)),
            "mae_mm": round(float(np.abs(diff[p_loc][lm_p]).mean()) * 1000.0, 2),
            "max_pred_m": round(float(preds_sub[p_loc][lm_p].max()), 4),
            "max_sim_m": round(float(y_sub[p_loc][lm_p].max()), 4),
            "sim_flooded_cells": int((y_sub[p_loc][lm_p] >= FLOOD_THRESHOLD_M).sum()),
            "pred_flooded_cells": int((preds_sub[p_loc][lm_p] >= FLOOD_THRESHOLD_M).sum()),
            "central_fp": c_fp,
            "south_fp": s_fp,
            **p_cls,
        }

    # Intervention-specific overall error + paired delta agreement inside this split
    idx_to_pos = {int(orig_i): pos for pos, orig_i in enumerate(idxs.tolist())}
    pair_map: dict[int, dict[str, int]] = defaultdict(dict)
    for pos, orig_i in enumerate(idxs.tolist()):
        gid = int(group_ids[orig_i])
        pair_map[gid]["base" if bool(is_baseline[orig_i]) else "prep"] = pos

    by_intervention: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["intervention_category"] for r in recs_sub}):
        c_loc = np.array([k for k, r in enumerate(recs_sub) if r["intervention_category"] == cat], dtype=np.int64)
        c_lm = land_mask[c_loc]
        c_diff = diff[c_loc][c_lm]
        c_cls = _calc_classification(preds_sub[c_loc][c_lm], y_sub[c_loc][c_lm])
        entry: dict[str, Any] = {
            "samples": int(len(c_loc)),
            "mae_mm": round(float(np.abs(c_diff).mean()) * 1000.0, 2),
            "rmse_mm": round(float(np.sqrt((c_diff ** 2).mean())) * 1000.0, 2),
            **c_cls,
        }
        if cat in ("clean_drains", "build_retention_pond", "raise_road", "relocate_residents"):
            sim_ds, pred_ds, delta_errs, neighbor_errs = [], [], [], []
            park_cnt, empty_cnt = 0, 0
            for gid, pinfo in pair_map.items():
                if "base" not in pinfo or "prep" not in pinfo:
                    continue
                pb, pp = pinfo["base"], pinfo["prep"]
                rec_p = recs_sub[pp]
                if rec_p["intervention_category"] != cat:
                    continue
                iv = rec_p["interventions"][0]
                row, col = iv["row"], iv["col"]
                if cat == "build_retention_pond":
                    # Distinguish park vs empty using X baseline permeability (0.90 park vs 0.50 empty)
                    if X_sub[pb, 10, row, col] >= 0.85:
                        park_cnt += 1
                    else:
                        empty_cnt += 1
                sd = float(y_sub[pp, row, col] - y_sub[pb, row, col]) * 1000.0
                pd = float(preds_sub[pp, row, col] - preds_sub[pb, row, col]) * 1000.0
                sim_ds.append(sd)
                pred_ds.append(pd)
                delta_errs.append(abs(pd - sd))
                if cat == "raise_road":
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = row + dr, col + dc
                        if 0 <= nr < 15 and 0 <= nc < 15 and land_mask[0, nr, nc]:
                            nsd = float(y_sub[pp, nr, nc] - y_sub[pb, nr, nc]) * 1000.0
                            npd = float(preds_sub[pp, nr, nc] - preds_sub[pb, nr, nc]) * 1000.0
                            neighbor_errs.append(abs(npd - nsd))
            if sim_ds:
                entry["paired_local_delta_mae_mm"] = round(float(np.mean(delta_errs)), 2)
                entry["mean_sim_local_delta_mm"] = round(float(np.mean(sim_ds)), 2)
                entry["mean_pred_local_delta_mm"] = round(float(np.mean(pred_ds)), 2)
            if cat == "build_retention_pond":
                entry["standalone_park_pairs"] = park_cnt
                entry["standalone_empty_pairs"] = empty_cnt
            if cat == "raise_road" and neighbor_errs:
                entry["neighbor_spillover_delta_mae_mm"] = round(float(np.mean(neighbor_errs)), 2)
            if cat == "relocate_residents":
                max_reloc_diff = max(
                    (
                        float(np.abs(preds_sub[p["prep"]] - preds_sub[p["base"]]).max())
                        for p in pair_map.values()
                        if "base" in p and "prep" in p and recs_sub[p["prep"]]["intervention_category"] == "relocate_residents"
                    ),
                    default=0.0,
                )
                entry["max_relocation_pred_diff_m"] = max_reloc_diff
        by_intervention[cat] = entry

    return {
        "samples": int(len(idxs)),
        "mae_mm": round(float(np.abs(land_diff).mean()) * 1000.0, 2),
        "rmse_mm": round(float(np.sqrt((land_diff ** 2).mean())) * 1000.0, 2),
        "max_abs_err_mm": round(float(np.abs(land_diff).max()) * 1000.0, 2),
        "bias_mm": round(float(land_diff.mean()) * 1000.0, 2),
        **cls_overall,
        "by_district": by_district,
        "district_mae_spread_mm": district_spread_mm,
        "water_channel_boundary": adj_stats,
        "by_rainfall_band": by_band,
        "low_rainfall_and_presets": low_rain_details,
        "by_intervention": by_intervention,
        "timing": {
            "batch_total_ms": round(batch_infer_ms, 2),
            "single_sample_pytorch_ms": round(single_ms, 3),
        },
    }


def train_single_experiment(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    rainfall_mm: np.ndarray,
    sample_weights_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: FineTuneConfig,
    ckpt_out: Path,
    device: torch.device,
    logger: logging.Logger,
) -> dict[str, Any]:
    set_deterministic_seed(cfg.seed)
    model = FloodCNNv2_1(in_channels=11, hidden_channels=32).to(device)
    init_state = torch.load(cfg.init_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(init_state)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6
    )

    X_train = torch.from_numpy(X[train_idx].astype(np.float32))
    y_train = torch.from_numpy(y[train_idx].astype(np.float32)).unsqueeze(1)
    w_train = torch.from_numpy(sample_weights_all[train_idx].astype(np.float32))
    train_loader = DataLoader(
        TensorDataset(X_train, y_train, w_train),
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    X_val_np = X[val_idx]
    y_val_np = y[val_idx]
    r_val_np = rainfall_mm[val_idx]
    val_land_mask = X_val_np[:, 6] < 0.5

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    history: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for xb, yb, wb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)
            land = 1.0 - xb[:, 6:7]
            optimizer.zero_grad()
            pred = model(xb)
            loss = _masked_weighted_smooth_l1(pred, yb, land, wb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            for p_name, param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise RuntimeError(f"Non-finite gradient in {p_name} at epoch {epoch}")
            optimizer.step()
            train_loss_sum += float(loss.item()) * xb.size(0)
            train_count += xb.size(0)

        avg_train_loss = train_loss_sum / max(1, train_count)

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(X_val_np).to(device)
            yv = torch.from_numpy(y_val_np).unsqueeze(1).to(device)
            lv = 1.0 - xv[:, 6:7]
            pv = model(xv)
            val_loss = float(_masked_weighted_smooth_l1(pv, yv, lv, torch.ones(len(xv), device=device)).item())
            if not np.isfinite(val_loss):
                raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
            pv_np = pv.squeeze(1).cpu().numpy()
            pv_np[r_val_np == 0.0] = 0.0
            val_mae_mm = float(np.abs((pv_np - y_val_np)[val_land_mask]).mean()) * 1000.0
            low_val_mask = (r_val_np > 0.0) & (r_val_np <= 200.0)
            low_fp = int(np.logical_and(pv_np[low_val_mask] >= FLOOD_THRESHOLD_M, y_val_np[low_val_mask] < FLOOD_THRESHOLD_M).sum()) if np.any(low_val_mask) else 0

        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 7),
                "val_loss": round(val_loss, 7),
                "val_mae_mm": round(val_mae_mm, 3),
                "val_low_rain_fp": low_fp,
                "lr": lr_now,
            }
        )

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0 or patience_counter == 0:
            logger.info(
                "[%s] epoch=%02d train_loss=%.6f val_loss=%.6f val_mae=%.2fmm low_fp=%d lr=%.2e",
                name,
                epoch,
                avg_train_loss,
                val_loss,
                val_mae_mm,
                low_fp,
                lr_now,
            )

        if patience_counter >= cfg.early_stopping_patience:
            logger.info("[%s] Early stopping at epoch %d (best epoch %d)", name, epoch, best_epoch)
            break

    elapsed_s = time.perf_counter() - t_start
    assert best_state_dict is not None
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, ckpt_out)
    return {
        "experiment": name,
        "checkpoint": str(ckpt_out),
        "checkpoint_sha256": sha256_file(ckpt_out),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 7),
        "duration_s": round(elapsed_s, 2),
        "history": history,
    }


def select_candidate_on_validation(val_a: dict[str, Any], val_b: dict[str, Any]) -> tuple[str, str]:
    """Select winning candidate strictly from validation metrics using Phase 3.4 priorities."""
    def score_tuple(val: dict[str, Any]):
        low_fp = val["low_rainfall_and_presets"].get("all_gt0_le200mm", {}).get("fp", 0)
        mae = val["mae_mm"]
        rmse = val["rmse_mm"]
        spread = val["district_mae_spread_mm"]
        pond_err = val["by_intervention"].get("build_retention_pond", {}).get("paired_local_delta_mae_mm", 0.0)
        road_err = val["by_intervention"].get("raise_road", {}).get("paired_local_delta_mae_mm", 0.0)
        reloc_ok = 0.0 if val["by_intervention"].get("relocate_residents", {}).get("max_relocation_pred_diff_m", 0.0) == 0.0 else 1e9
        # Lower is better across every criterion
        return (reloc_ok, low_fp, round(mae, 1), round(rmse, 1), round(spread, 1), round(pond_err + road_err, 1))

    sa = score_tuple(val_a)
    sb = score_tuple(val_b)
    if sb < sa:
        return "experiment_b", f"Experiment B outranked A on validation tuple {sb} vs {sa}"
    return "experiment_a", f"Experiment A outranked/matched B on validation tuple {sa} vs {sb}"


def run_training_pipeline(
    run_dir: Path = DEFAULT_RUN_DIR,
    models_out_dir: Path = DEFAULT_MODELS_V2_2_DIR,
    config: FineTuneConfig = FineTuneConfig(),
) -> dict[str, Any]:
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    target_ckpt = models_out_dir / "flood_cnn_v2_2_best.pth"
    if target_ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {target_ckpt}")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training.log"
    logger = logging.getLogger("navapur_v2_2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)

    device = get_device()
    logger.info("Using PyTorch device: %s (MPS available=%s)", device, torch.backends.mps.is_available())

    meta = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    records = meta["records"]
    with np.load(PILOT_NPZ) as data:
        X = data["X"]
        y = data["y"]
        rain = data["rainfall_mm"]
        group_ids = data["group_ids"]
        is_base = data["is_baseline"]

    manifest = build_leakage_aware_split_manifest(
        X=X, y=y, rainfall_mm=rain, group_ids=group_ids, is_baseline=is_base, records=records, seed=config.seed
    )
    manifest_path = run_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved leakage-aware split manifest: %s", manifest["split_breakdown"]["train"]["sample_count"])

    train_idx = np.asarray(manifest["split_indices"]["train"], dtype=np.int64)
    val_idx = np.asarray(manifest["split_indices"]["val"], dtype=np.int64)
    test_idx = np.asarray(manifest["split_indices"]["test"], dtype=np.int64)

    # Verify canonical vs drain_clog_variant labels directly from metadata
    is_canon = np.array([r["variant"] == "canonical" for r in records], dtype=bool)
    assert int(is_canon.sum()) == 352 and int((~is_canon).sum()) == 848

    # Weight arrays (normalized on training split so mean weight == 1.0)
    weights_a = np.ones(len(X), dtype=np.float32)
    raw_weights_b = np.where(is_canon, config.canonical_weight, config.variant_weight).astype(np.float32)
    train_scale_b = float(raw_weights_b[train_idx].mean())
    weights_b = (raw_weights_b / train_scale_b).astype(np.float32)

    # 1. Baseline evaluation of Frozen General V2.1 on leak-free val & test
    base_model = FloodCNNv2_1(in_channels=11, hidden_channels=32).to(device)
    base_model.load_state_dict(torch.load(config.init_checkpoint, map_location=device, weights_only=True))
    v2_1_val = evaluate_model_on_indices(base_model, X, y, rain, group_ids, is_base, records, val_idx, device)
    v2_1_test = evaluate_model_on_indices(base_model, X, y, rain, group_ids, is_base, records, test_idx, device)

    # 2. Train Experiment A (equal weighting) and Experiment B (2.25x canonical weighting)
    ckpt_a = run_dir / "exp_a_equal_best.pth"
    ckpt_b = run_dir / "exp_b_canonical_weighted_best.pth"

    train_res_a = train_single_experiment(
        "Experiment_A_Equal", X, y, rain, weights_a, train_idx, val_idx, config, ckpt_a, device, logger
    )
    train_res_b = train_single_experiment(
        "Experiment_B_CanonicalWeighted", X, y, rain, weights_b, train_idx, val_idx, config, ckpt_b, device, logger
    )

    model_a = FloodCNNv2_1(in_channels=11, hidden_channels=32).to(device)
    model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
    val_a = evaluate_model_on_indices(model_a, X, y, rain, group_ids, is_base, records, val_idx, device)

    model_b = FloodCNNv2_1(in_channels=11, hidden_channels=32).to(device)
    model_b.load_state_dict(torch.load(ckpt_b, map_location=device, weights_only=True))
    val_b = evaluate_model_on_indices(model_b, X, y, rain, group_ids, is_base, records, val_idx, device)

    # Select strictly from validation metrics
    winner_key, selection_reason = select_candidate_on_validation(val_a, val_b)
    winner_ckpt_src = ckpt_a if winner_key == "experiment_a" else ckpt_b
    winner_model = model_a if winner_key == "experiment_a" else model_b
    logger.info("Selected %s on validation: %s", winner_key, selection_reason)

    # Evaluate selected winner ONCE on held-out test split (and also save candidate comparisons transparently)
    winner_test = evaluate_model_on_indices(winner_model, X, y, rain, group_ids, is_base, records, test_idx, device)

    # Save selected V2.2 checkpoint inside run_dir AND ai/models/v2_2/ + ONNX export check
    selected_run_ckpt = run_dir / "flood_cnn_v2_2_selected.pth"
    selected_run_ckpt.write_bytes(winner_ckpt_src.read_bytes())

    models_out_dir.mkdir(parents=True, exist_ok=True)
    target_ckpt.write_bytes(winner_ckpt_src.read_bytes())

    # Export ONNX copy in ai/models/v2_2/ and verify parity
    import onnx
    import onnxruntime as ort

    target_onnx = models_out_dir / "flood_cnn_v2_2.onnx"
    winner_cpu = FloodCNNv2_1(in_channels=11, hidden_channels=32)
    winner_cpu.load_state_dict(torch.load(target_ckpt, map_location="cpu", weights_only=True))
    winner_cpu.eval()
    dummy = torch.randn(1, 11, 15, 15, dtype=torch.float32)
    torch.onnx.export(
        winner_cpu,
        dummy,
        str(target_onnx),
        dynamo=False,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["city_input"],
        output_names=["flood_depth"],
        dynamic_axes={"city_input": {0: "batch"}, "flood_depth": {0: "batch"}},
    )
    onnx.checker.check_model(onnx.load(str(target_onnx)))

    ort_sess = ort.InferenceSession(str(target_onnx), providers=["CPUExecutionProvider"])
    pt_test_preds = predict_batch(winner_cpu, X[test_idx], rain[test_idx], torch.device("cpu"))
    ort_preds = []
    iname = ort_sess.get_inputs()[0].name
    for j in range(len(test_idx)):
        out = ort_sess.run(None, {iname: np.ascontiguousarray(X[test_idx][j : j + 1])})[0][0, 0].astype(np.float32)
        if rain[test_idx][j] == 0.0:
            out.fill(0.0)
        ort_preds.append(out)
    ort_arr = np.asarray(ort_preds, dtype=np.float32)
    onnx_parity_max_diff = float(np.abs(ort_arr - pt_test_preds).max())

    # Preserve canonical baselines diagnostics (strictly observational)
    canon_preset_check = {}
    for p_val in (100.0, 145.0, 195.0):
        # Find canonical or representative baseline sample in full pilot for diagnostic observation of 100/145/195
        cand = [i for i in range(len(X)) if is_base[i] and abs(float(rain[i]) - p_val) < 0.01]
        if cand:
            idx_c = cand[0]
            with torch.no_grad():
                p_v21 = base_model(torch.from_numpy(X[idx_c : idx_c + 1]).to(device)).squeeze().cpu().numpy()
                p_v22 = winner_model(torch.from_numpy(X[idx_c : idx_c + 1]).to(device)).squeeze().cpu().numpy()
            lm = X[idx_c, 6] < 0.5
            canon_preset_check[f"{int(p_val)}mm"] = {
                "sample_index": int(idx_c),
                "split": "train" if idx_c in train_idx else ("val" if idx_c in val_idx else "test"),
                "variant": records[idx_c]["variant"],
                "v2_1_fp": int(np.logical_and(p_v21[lm] >= FLOOD_THRESHOLD_M, y[idx_c, lm] < FLOOD_THRESHOLD_M).sum()),
                "v2_2_fp": int(np.logical_and(p_v22[lm] >= FLOOD_THRESHOLD_M, y[idx_c, lm] < FLOOD_THRESHOLD_M).sum()),
                "v2_1_max_m": round(float(p_v21[lm].max()), 4),
                "v2_2_max_m": round(float(p_v22[lm].max()), 4),
                "sim_max_m": round(float(y[idx_c, lm].max()), 4),
            }

    summary_payload = {
        "config": asdict(config),
        "device_used": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "checksums": {
            "pilot_npz_sha256": sha256_file(PILOT_NPZ),
            "pilot_json_sha256": sha256_file(PILOT_JSON),
            "general_v2_1_pth_sha256": sha256_file(GENERAL_V2_1_PTH),
            "exp_a_pth_sha256": train_res_a["checkpoint_sha256"],
            "exp_b_pth_sha256": train_res_b["checkpoint_sha256"],
            "selected_v2_2_pth_sha256": sha256_file(target_ckpt),
            "selected_v2_2_onnx_sha256": sha256_file(target_onnx),
        },
        "weighting_info": {
            "train_canonical_count": int(is_canon[train_idx].sum()),
            "train_variant_count": int((~is_canon[train_idx]).sum()),
            "exp_b_normalization_divisor": round(train_scale_b, 6),
            "exp_b_mean_weight_train": round(float(weights_b[train_idx].mean()), 6),
        },
        "training_runs": {
            "experiment_a": train_res_a,
            "experiment_b": train_res_b,
        },
        "validation_comparison": {
            "general_v2_1": v2_1_val,
            "experiment_a": val_a,
            "experiment_b": val_b,
        },
        "selection": {
            "winner": winner_key,
            "reason": selection_reason,
        },
        "held_out_test_evaluation": {
            "general_v2_1": v2_1_test,
            "selected_v2_2": winner_test,
        },
        "preset_fp_diagnostic": canon_preset_check,
        "onnx_parity_max_diff_m": onnx_parity_max_diff,
    }

    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    (run_dir / "evaluation_report.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> int:
    res = run_training_pipeline()
    print("Training & Evaluation Completed cleanly. Selected:", res["selection"]["winner"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

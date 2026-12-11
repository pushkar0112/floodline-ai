"""Independent read-only audit script for Phase 3.2 Navapur pilot dataset.

Does NOT modify dataset files, model weights, or game files. Inspects and
recomputes accounting, pairing invariance, split integrity, drain-clogging
balance, and frozen CNN V2.1 error root causes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ai.encoding_v2_1 import CHANNELS_V2_1
from ai.flood_predictor_v2_1 import DEFAULT_ONNX_V2_1_PATH, DEFAULT_OV_V2_1_PATH, FloodPredictorV2_1
from game.game_state import CityState
from simulation.flood_engine import FLOOD_THRESHOLD_M
from simulation.numerical_solver_v1 import run_flood_simulation as run_numerical_solver
from simulation.schema_adapter import (
    CLOGGED_DRAIN_BLOCKAGE,
    SURFACE_PERMEABILITY_BY_TILE_TYPE,
    city_state_to_reference_grid,
)

DEFAULT_NPZ = Path("data/navapur_v1/navapur_dataset_pilot.npz")
DEFAULT_JSON = Path("data/navapur_v1/navapur_dataset_pilot.json")


def _binary_metrics(pred_land: np.ndarray, sim_land: np.ndarray, thresh: float = FLOOD_THRESHOLD_M) -> dict[str, Any]:
    p = pred_land >= thresh
    s = sim_land >= thresh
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


def run_audit(npz_path: Path = DEFAULT_NPZ, json_path: Path = DEFAULT_JSON) -> dict[str, Any]:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    npz_bytes_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    json_bytes_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()

    with np.load(npz_path) as data:
        X = data["X"]
        y = data["y"]
        rain = data["rainfall_mm"]
        group_ids = data["group_ids"]
        is_base = data["is_baseline"]
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
        test_idx = data["test_idx"]

    n = len(X)
    cs_canonical = CityState()
    ref_canonical = city_state_to_reference_grid(cs_canonical)

    # Canonical geography masks
    canon_water = np.array([[t.tile_type == "water" for t in row] for row in cs_canonical.grid], dtype=bool)
    canon_res = np.array([[t.tile_type == "residential" for t in row] for row in cs_canonical.grid], dtype=bool)
    canon_road = np.array([[t.tile_type == "road" for t in row] for row in cs_canonical.grid], dtype=bool)
    canon_drain = np.array([[t.tile_type == "drainage" for t in row] for row in cs_canonical.grid], dtype=bool)
    canon_land = ~canon_water

    canon_base_perm = np.array(
        [[SURFACE_PERMEABILITY_BY_TILE_TYPE[t.tile_type] for t in row] for row in cs_canonical.grid],
        dtype=np.float32,
    )
    canon_elev_norm = np.array([[t.elevation_m / 10.0 for t in row] for row in cs_canonical.grid], dtype=np.float32)

    # 1. Independent array & channel accounting
    accounting_discrepancies: list[str] = []
    if n != 1200 or X.shape != (1200, 11, 15, 15) or y.shape != (1200, 15, 15):
        accounting_discrepancies.append(f"Unexpected shapes: X={X.shape}, y={y.shape}")
    if X.dtype != np.float32 or y.dtype != np.float32:
        accounting_discrepancies.append(f"Unexpected dtypes: X={X.dtype}, y={y.dtype}")
    if npz_bytes_sha != meta.get("npz_sha256"):
        accounting_discrepancies.append("NPZ SHA-256 does not match JSON metadata")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        accounting_discrepancies.append("Non-finite values in X or y")
    if float(X.min()) < 0.0 or float(X.max()) > 1.0:
        accounting_discrepancies.append(f"X out of [0,1]: [{X.min()}, {X.max()}]")
    if float(y.min()) < 0.0:
        accounting_discrepancies.append(f"Negative depth in y: {y.min()}")
    if not np.all(X[:, 5] == 0.0):
        accounting_discrepancies.append("Channel 5 is not identically zero")

    # Channel 6, 7, 8 vs Navapur fixed geometry
    for i in range(n):
        if not np.array_equal(X[i, 6] >= 0.5, canon_water):
            accounting_discrepancies.append(f"Sample {i}: ch6 water mask mismatch")
            break
        if not np.array_equal(X[i, 7] >= 0.5, canon_res):
            accounting_discrepancies.append(f"Sample {i}: ch7 residential mask mismatch")
            break
        if not np.array_equal(X[i, 8] >= 0.5, canon_road):
            accounting_discrepancies.append(f"Sample {i}: ch8 road mask mismatch")
            break
        if not np.allclose(X[i, 9], rain[i] / 1000.0, atol=1e-6):
            accounting_discrepancies.append(f"Sample {i}: ch9 rainfall encoding mismatch")
            break
        expected_perm = np.where(
            X[i, 3] >= 0.5,
            np.minimum(1.0, canon_base_perm + 0.4),
            canon_base_perm,
        )
        if not np.allclose(X[i, 10], expected_perm, atol=1e-5):
            accounting_discrepancies.append(f"Sample {i}: ch10 permeability encoding mismatch")
            break
        if np.any(y[i, canon_water] != 0.0):
            accounting_discrepancies.append(f"Sample {i}: nonzero depth on water cells")
            break

    # Cross-check metadata counts directly against records and arrays
    records = meta["records"]
    recomputed_band_counts = dict(Counter(r["rainfall_band"] for r in records))
    recomputed_iv_counts = dict(Counter(r["intervention_category"] for r in records))
    recomputed_variant_counts = dict(
        Counter("canonical" if r["variant"] == "canonical" else "drain_clog_variant" for r in records)
    )
    recomputed_land_stats = {
        "min_m": float(y[:, canon_land].min()),
        "max_m": float(y[:, canon_land].max()),
        "mean_m": float(y[:, canon_land].mean()),
        "flooded_fraction": float((y[:, canon_land] >= FLOOD_THRESHOLD_M).mean()),
    }
    if len(records) != n:
        accounting_discrepancies.append(f"records len {len(records)} != {n}")
    if recomputed_band_counts != meta["rainfall_band_counts"]:
        accounting_discrepancies.append("rainfall_band_counts mismatch")
    if recomputed_iv_counts != meta["intervention_category_counts"]:
        accounting_discrepancies.append("intervention_category_counts mismatch")
    if recomputed_variant_counts != meta["variant_counts"]:
        accounting_discrepancies.append("variant_counts mismatch")

    # Verify numerical simulator reproduction directly from encoded X channels on all 1200 samples
    solver_max_diff_m = 0.0
    for i in range(n):
        synth_grid = []
        for r in range(15):
            row_list = []
            for c in range(15):
                is_w = bool(X[i, 6, r, c] >= 0.5)
                row_list.append(
                    {
                        "tile_type": "lake" if is_w else "empty",
                        "elevation": float(X[i, 0, r, c]) * 10.0,
                        "drainage_capacity": float(X[i, 1, r, c]) * 100.0,
                        "drainage_blockage": float(X[i, 2, r, c]),
                        "surface_permeability": float(X[i, 10, r, c]),
                        "water_level": 0.0,
                    }
                )
            synth_grid.append(row_list)
        sim_check = run_numerical_solver(synth_grid, rainfall_mm=float(rain[i]), steps=12)
        d_re = np.asarray(sim_check["final_depth_grid_m"], dtype=np.float32)
        solver_max_diff_m = max(solver_max_diff_m, float(np.abs(d_re - y[i]).max()))

    # 2. Scenario pairing audit across all 600 groups
    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids.tolist()):
        groups_map[int(gid)].append(idx)

    split_lookup: dict[int, str] = {}
    for sp_name, sp_idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for idx in sp_idx.tolist():
            split_lookup[int(idx)] = sp_name

    pairing_issues: list[str] = []
    park_pond_count = 0
    empty_pond_count = 0
    pond_coords: set[tuple[int, int]] = set()
    road_coords: set[tuple[int, int]] = set()
    drain_coords: set[tuple[int, int]] = set()
    reloc_coords: set[tuple[int, int]] = set()

    for gid in range(600):
        idxs = groups_map.get(gid, [])
        if len(idxs) != 2:
            pairing_issues.append(f"Group {gid}: expected 2 members, got {len(idxs)}")
            continue
        i0, i1 = idxs
        ib, ip = (i0, i1) if is_base[i0] and not is_base[i1] else (i1, i0)
        if not (is_base[ib] and not is_base[ip]):
            pairing_issues.append(f"Group {gid}: invalid baseline/prepared flags")
            continue
        if float(rain[ib]) != float(rain[ip]):
            pairing_issues.append(f"Group {gid}: rainfall mismatch {rain[ib]} vs {rain[ip]}")
        if split_lookup.get(ib) != split_lookup.get(ip):
            pairing_issues.append(f"Group {gid}: split mismatch {split_lookup.get(ib)} vs {split_lookup.get(ip)}")
        if records[ib]["variant"] != records[ip]["variant"]:
            pairing_issues.append(f"Group {gid}: base variant mismatch")

        prep_rec = records[ip]
        ivs = prep_rec["interventions"]
        if not ivs:
            pairing_issues.append(f"Group {gid}: prepared record has empty interventions")
        target_set = {(iv["row"], iv["col"]) for iv in ivs}
        hydro_target_set = {
            (iv["row"], iv["col"]) for iv in ivs if iv["intervention_type"] != "relocate_residents"
        }
        if len(target_set) != len(ivs):
            pairing_issues.append(f"Group {gid}: duplicate tile targeted in same plan")

        # Check exact channel differences occur ONLY on non-relocate intervention target tiles
        diff_mask = np.any(np.abs(X[ip] - X[ib]) > 1e-6, axis=0)
        diff_coords = {(r, c) for r in range(15) for c in range(15) if diff_mask[r, c]}

        if prep_rec["intervention_category"] == "relocate_residents":
            if diff_coords:
                pairing_issues.append(f"Group {gid}: relocate changed encoded tensor at {diff_coords}")
            if not np.array_equal(y[ib], y[ip]):
                pairing_issues.append(f"Group {gid}: relocate altered simulated depth")
        else:
            if diff_coords != hydro_target_set:
                pairing_issues.append(f"Group {gid}: encoded tensor diffs {diff_coords} != hydro metadata {hydro_target_set}")

        for iv in ivs:
            r, c, iv_type = iv["row"], iv["col"], iv["intervention_type"]
            orig_t = cs_canonical.grid[r][c].tile_type
            if iv_type == "build_retention_pond":
                pond_coords.add((r, c))
                if orig_t == "park":
                    park_pond_count += 1
                elif orig_t == "empty":
                    empty_pond_count += 1
                else:
                    pairing_issues.append(f"Group {gid}: invalid pond tile {orig_t}")
                if X[ip, 3, r, c] != 1.0:
                    pairing_issues.append(f"Group {gid}: ch3 not set on pond ({r},{c})")
            elif iv_type == "clean_drains":
                drain_coords.add((r, c))
                if orig_t != "drainage" or X[ip, 2, r, c] != 0.0:
                    pairing_issues.append(f"Group {gid}: invalid clean_drains at ({r},{c})")
            elif iv_type == "raise_road":
                road_coords.add((r, c))
                if orig_t != "road" or X[ip, 4, r, c] != 1.0:
                    pairing_issues.append(f"Group {gid}: invalid raise_road at ({r},{c})")
                if not np.isclose(X[ip, 0, r, c] - X[ib, 0, r, c], 0.09, atol=1e-4):
                    pairing_issues.append(f"Group {gid}: raise_road elevation delta != +0.9m")
            elif iv_type == "relocate_residents":
                reloc_coords.add((r, c))
                if orig_t != "residential":
                    pairing_issues.append(f"Group {gid}: invalid relocate at ({r},{c})")

    # 3. Split integrity & cross-split collision checks
    split_idx_map = {"train": train_idx, "val": val_idx, "test": test_idx}
    x_hashes: dict[str, dict[bytes, int]] = {"train": {}, "val": {}, "test": {}}
    y_hashes_nonzero: dict[str, dict[bytes, int]] = {"train": {}, "val": {}, "test": {}}
    for sp, idxs in split_idx_map.items():
        for i in idxs.tolist():
            xb = X[i].tobytes()
            x_hashes[sp].setdefault(xb, i)
            if rain[i] > 0.0:
                yb = y[i].tobytes()
                y_hashes_nonzero[sp].setdefault(yb, i)

    cross_split_x_dupes = {
        "train_val": len(set(x_hashes["train"]) & set(x_hashes["val"])),
        "train_test": len(set(x_hashes["train"]) & set(x_hashes["test"])),
        "val_test": len(set(x_hashes["val"]) & set(x_hashes["test"])),
    }
    cross_split_x_dupe_examples = []
    for sp_a, sp_b in (("train", "val"), ("train", "test"), ("val", "test")):
        for xb in sorted(set(x_hashes[sp_a]) & set(x_hashes[sp_b])):
            ia = x_hashes[sp_a][xb]
            ib = x_hashes[sp_b][xb]
            cross_split_x_dupe_examples.append({
                "splits": f"{sp_a}<->{sp_b}",
                "idx_a": ia,
                "idx_b": ib,
                "rainfall_mm": float(rain[ia]),
                "variant": records[ia]["variant"],
                "cat_a": records[ia]["intervention_category"],
                "cat_b": records[ib]["intervention_category"],
            })
    cross_split_y_dupes = {
        "train_val": len(set(y_hashes_nonzero["train"]) & set(y_hashes_nonzero["val"])),
        "train_test": len(set(y_hashes_nonzero["train"]) & set(y_hashes_nonzero["test"])),
        "val_test": len(set(y_hashes_nonzero["val"]) & set(y_hashes_nonzero["test"])),
    }

    per_split_breakdown = {}
    for sp, idxs in split_idx_map.items():
        recs = [records[i] for i in idxs.tolist()]
        per_split_breakdown[sp] = {
            "samples": len(recs),
            "groups": len({r["scenario_group_id"] for r in recs}),
            "bands": dict(Counter(r["rainfall_band"] for r in recs)),
            "interventions": dict(Counter(r["intervention_category"] for r in recs)),
            "variants": dict(Counter("canonical" if r["variant"] == "canonical" else "drain_clog_variant" for r in recs)),
        }

    # 4. Drain-clogging distribution audit & depth impact measurement
    clog_counts_per_variant = []
    clog_counts_by_split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i in range(n):
        c_cnt = int(np.sum((X[i, 2] > 0.1) & canon_drain))
        clog_counts_per_variant.append(c_cnt)
        clog_counts_by_split[split_lookup[i]].append(c_cnt)

    # Measure empirical hydrological difference between canonical Navapur baseline and clogged variants at 145, 300, 450mm
    drain_variant_depth_diffs = {}
    for test_rain in (145.0, 300.0, 450.0):
        canon_grid = city_state_to_reference_grid(cs_canonical)
        y_canon = np.asarray(run_numerical_solver(canon_grid, rainfall_mm=test_rain, steps=12)["final_depth_grid_m"], dtype=np.float32)
        base_variant_idxs = [
            i for i in range(n)
            if is_base[i] and abs(float(rain[i]) - test_rain) < 1.0 and records[i]["variant"] != "canonical"
        ]
        # Compare simulated canonical depth vs matched-rain clogged variants from dataset or direct probe
        diffs_12 = []
        diffs_24 = []
        for k, target_c in ((12, "min_clog_12"), (24, "max_clog_24")):
            cs_v = CityState()
            d_tiles = [t for row in cs_v.grid for t in row if t.tile_type == "drainage"]
            for idx_d, dt in enumerate(d_tiles):
                clog = idx_d < k
                dt.drain_clogged = clog
                dt.drainage_capacity = 0.32 if clog else 0.78
            y_v = np.asarray(run_numerical_solver(city_state_to_reference_grid(cs_v), rainfall_mm=test_rain, steps=12)["final_depth_grid_m"], dtype=np.float32)
            diff_l = np.abs(y_v[canon_land] - y_canon[canon_land]) * 1000.0
            (diffs_12 if k == 12 else diffs_24).append({"mean_abs_mm": round(float(diff_l.mean()), 2), "max_abs_mm": round(float(diff_l.max()), 2)})
        drain_variant_depth_diffs[str(test_rain)] = {
            "12_clogged_vs_canonical": diffs_12[0],
            "24_clogged_vs_canonical": diffs_24[0],
            "base_variant_count_in_dataset": len(base_variant_idxs),
        }

    # 5. Frozen CNN V2.1 error audit using existing ONNX or OpenVINO runtime
    use_ov = importlib.util.find_spec("openvino") is not None
    if use_ov:
        import openvino as ov
        core = ov.Core()
        comp = core.compile_model(str(DEFAULT_OV_V2_1_PATH), "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
        req = comp.create_infer_request()
        oport = comp.output(0)
        preds = np.empty_like(y)
        for i in range(n):
            p = req.infer({0: np.ascontiguousarray(X[i : i + 1])})[oport][0, 0].astype(np.float32)
            if rain[i] == 0.0:
                p.fill(0.0)
            preds[i] = p
        backend_used = "openvino"
    else:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(DEFAULT_ONNX_V2_1_PATH), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        preds = np.empty_like(y)
        for i in range(n):
            p = sess.run(None, {iname: np.ascontiguousarray(X[i : i + 1])})[0][0, 0].astype(np.float32)
            if rain[i] == 0.0:
                p.fill(0.0)
            preds[i] = p
        backend_used = "onnxruntime"

    # Canonical vs variant error comparison & low-rainfall false-positive root cause trace
    canon_idx = np.array([i for i in range(n) if records[i]["variant"] == "canonical"], dtype=np.int64)
    var_idx = np.array([i for i in range(n) if records[i]["variant"] != "canonical"], dtype=np.int64)

    def _err(idxs: np.ndarray) -> dict[str, Any]:
        d = (preds[idxs] - y[idxs])[:, canon_land]
        bm = _binary_metrics(preds[idxs][:, canon_land], y[idxs][:, canon_land])
        return {
            "n": int(len(idxs)),
            "mae_mm": round(float(np.abs(d).mean()) * 1000, 2),
            "rmse_mm": round(float(np.sqrt((d ** 2).mean())) * 1000, 2),
            "bias_mm": round(float(d.mean()) * 1000, 2),
            **bm,
        }

    # Detailed trace of ALL false-positive cells at 100/145/195 mm baselines
    fp_details = {}
    for p_rain in (100.0, 145.0, 195.0):
        match = [
            i for i in range(n)
            if is_base[i] and abs(float(rain[i]) - p_rain) < 0.01
        ]
        # Prefer canonical if present
        canon_match = [i for i in match if records[i]["variant"] == "canonical"]
        chosen_list = canon_match or match
        if chosen_list:
            idx_m = chosen_list[0]
            fp_cells = []
            for r in range(15):
                for c in range(15):
                    if canon_land[r, c] and preds[idx_m, r, c] >= FLOOD_THRESHOLD_M and y[idx_m, r, c] < FLOOD_THRESHOLD_M:
                        t = cs_canonical.grid[r][c]
                        fp_cells.append({
                            "row": r,
                            "col": c,
                            "district": t.district_id,
                            "tile_type": t.tile_type,
                            "elev_m": t.elevation_m,
                            "sim_m": round(float(y[idx_m, r, c]), 3),
                            "pred_m": round(float(preds[idx_m, r, c]), 3),
                            "err_mm": round(float(preds[idx_m, r, c] - y[idx_m, r, c]) * 1000, 1),
                        })
            fp_details[str(p_rain)] = {
                "variant": records[idx_m]["variant"],
                "fp_cell_count_single_baseline": len(fp_cells),
                "max_pred_m": round(float(preds[idx_m, canon_land].max()), 3),
                "max_sim_m": round(float(y[idx_m, canon_land].max()), 3),
                "fp_cells": sorted(fp_cells, key=lambda z: z["pred_m"], reverse=True)[:5],
            }

    # Retention pond split: empty vs park delta accuracy across >=200mm
    pond_breakdown = {"empty": [], "park": []}
    for gid in range(600):
        ib, ip = (groups_map[gid][0], groups_map[gid][1])
        if not is_base[ib]:
            ib, ip = ip, ib
        rec_p = records[ip]
        if rec_p["intervention_category"] == "build_retention_pond" and rain[ip] >= 200.0:
            iv = rec_p["interventions"][0]
            r, c = iv["row"], iv["col"]
            orig_t = cs_canonical.grid[r][c].tile_type
            sd = float(y[ip, r, c] - y[ib, r, c]) * 1000.0
            pd = float(preds[ip, r, c] - preds[ib, r, c]) * 1000.0
            pond_breakdown[orig_t].append((sd, pd))

    pond_summary = {
        k: {
            "count_ge200mm": len(v),
            "mean_sim_delta_mm": round(float(np.mean([x[0] for x in v])), 2) if v else 0.0,
            "mean_pred_delta_mm": round(float(np.mean([x[1] for x in v])), 2) if v else 0.0,
            "local_mae_mm": round(float(np.mean([abs(x[1] - x[0]) for x in v])), 2) if v else 0.0,
        }
        for k, v in pond_breakdown.items()
    }

    # Check if V2.1 predicts any non-zero difference on relocate_residents pairs
    max_reloc_pred_diff = 0.0
    for gid in range(600):
        ib, ip = (groups_map[gid][0], groups_map[gid][1])
        if not is_base[ib]:
            ib, ip = ip, ib
        if records[ip]["intervention_category"] == "relocate_residents":
            max_reloc_pred_diff = max(max_reloc_pred_diff, float(np.abs(preds[ip] - preds[ib]).max()))

    return {
        "npz_sha256": npz_bytes_sha,
        "json_sha256": json_bytes_sha,
        "accounting_discrepancies": accounting_discrepancies,
        "solver_reproduction_max_abs_diff_m": round(solver_max_diff_m, 7),
        "recomputed_band_counts": recomputed_band_counts,
        "recomputed_iv_counts": recomputed_iv_counts,
        "recomputed_variant_counts": recomputed_variant_counts,
        "recomputed_land_stats": recomputed_land_stats,
        "pairing_issues": pairing_issues,
        "intervention_tile_coverage": {
            "unique_pond_sites": len(pond_coords),
            "pond_empty_samples": empty_pond_count,
            "pond_park_samples": park_pond_count,
            "unique_road_sites": len(road_coords),
            "unique_drain_sites": len(drain_coords),
            "unique_relocate_sites": len(reloc_coords),
        },
        "cross_split_x_dupes": cross_split_x_dupes,
        "cross_split_x_dupe_examples": cross_split_x_dupe_examples,
        "cross_split_y_dupes_nonzero_rain": cross_split_y_dupes,
        "per_split_breakdown": per_split_breakdown,
        "drain_clog_count_min_max_mean": {
            "min": min(clog_counts_per_variant),
            "max": max(clog_counts_per_variant),
            "mean": round(float(np.mean(clog_counts_per_variant)), 2),
        },
        "drain_variant_hydrology_sensitivity_mm": drain_variant_depth_diffs,
        "cnn_backend_used": backend_used,
        "cnn_canonical_vs_variant": {
            "canonical": _err(canon_idx),
            "drain_clog_variant": _err(var_idx),
        },
        "cnn_low_rainfall_fp_root_causes": fp_details,
        "cnn_retention_pond_empty_vs_park_ge200mm": pond_summary,
        "cnn_max_reloc_pred_diff_m": max_reloc_pred_diff,
    }


def main() -> int:
    result = run_audit()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

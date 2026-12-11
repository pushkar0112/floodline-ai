"""Tests for dataset generation interface, strict guards, dry-run, and validation checks.

IMPORTANT:
All simulator outputs used in these tests are clearly labelled SYNTHETIC TEST FIXTURES
for testing validation, guards, and splitting logic only.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from ai.inference import MODEL_FEATURE_NAMES, build_model_input_tensor
from ai.training.dataset import split_dataset_by_group
from ai.training.generate_dataset import (
    SimulatorUnavailableError,
    build_scenario_city_state,
    generate_dataset_from_simulator,
    run_dataset_dry_run,
)
from ai.training.validate_dataset import (
    format_dataset_readiness_report,
    validate_dataset_and_build_report,
    verify_split_leakage,
)
from simulation.flood_engine import run_flood_simulation


def _synthetic_mock_simulator(city_state, rainfall_mm: float, steps: int = 12) -> dict:
    """SYNTHETIC TEST FIXTURE: Deterministic non-demo mock simulator output."""
    elev = city_state.get_elevation_matrix()
    rain_scale = float(rainfall_mm) / 150.0
    depth = np.maximum(0.0, (5.5 - elev) * 0.18 * rain_scale).astype(np.float32)
    return {
        "source": "SYNTHETIC_TEST_SIM",
        "is_demo": False,
        "rainfall_mm": float(rainfall_mm),
        "steps": steps,
        "frames": [depth * 0.5, depth],
        "final_depth_grid_m": depth,
    }


def _demo_placeholder_stub(city_state, rainfall_mm: float, steps: int = 12) -> dict:
    """SYNTHETIC TEST FIXTURE: Demo stub to verify dataset blocking guard."""
    out = _synthetic_mock_simulator(city_state, rainfall_mm, steps)
    out["is_demo"] = True
    out["source"] = "DEMO_PLACEHOLDER"
    return out


def test_generate_dataset_blocks_demo_flag_and_demo_source(tmp_path: Path) -> None:
    # 1. Explicit demo/placeholder engine (is_demo=True) rejected
    with pytest.raises(SimulatorUnavailableError, match="demo/placeholder"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "blocked1.npz",
            simulator_fn=_demo_placeholder_stub,
            base_seeds=(1, 2, 3),
            rainfall_levels_mm=(100.0,),
            steps=4,
        )
    assert not (tmp_path / "blocked1.npz").exists()

    # 2. Even if is_demo=False, source='DEMO_PLACEHOLDER' must still be rejected
    def _spoofed_demo(city_state, rainfall_mm: float, steps: int = 12) -> dict:
        out = _synthetic_mock_simulator(city_state, rainfall_mm, steps)
        out["source"] = "DEMO_PLACEHOLDER"
        return out

    with pytest.raises(SimulatorUnavailableError, match="DEMO_PLACEHOLDER"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "blocked2.npz",
            simulator_fn=_spoofed_demo,
            base_seeds=(1, 2, 3),
            rainfall_levels_mm=(100.0,),
            steps=4,
        )
    assert not (tmp_path / "blocked2.npz").exists()


def test_generate_dataset_rejects_missing_invalid_shape_nan_inf_and_negative(tmp_path: Path) -> None:
    # 1. Missing final_depth_grid_m / non-dict output
    with pytest.raises(SimulatorUnavailableError):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "nondict.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: None,  # type: ignore[return-value]
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )

    with pytest.raises(ValueError, match="final_depth_grid_m"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "missing_final.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: {
                "source": "SYNTHETIC_TEST_SIM",
                "is_demo": False,
                "frames": [np.zeros((15, 15), dtype=np.float32)],
            },
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )

    # 2. Wrong dimensions (8x8)
    with pytest.raises(ValueError, match="shape"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "bad_dim.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: {
                "source": "SYNTHETIC_TEST_SIM",
                "is_demo": False,
                "final_depth_grid_m": np.zeros((8, 8), dtype=np.float32),
            },
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )

    # 3. NaN target
    nan_grid = np.zeros((15, 15), dtype=np.float32)
    nan_grid[3, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "nan.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: {
                "source": "SYNTHETIC_TEST_SIM",
                "is_demo": False,
                "final_depth_grid_m": nan_grid,
            },
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )

    # 4. Inf target
    inf_grid = np.zeros((15, 15), dtype=np.float32)
    inf_grid[5, 5] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "inf.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: {
                "source": "SYNTHETIC_TEST_SIM",
                "is_demo": False,
                "final_depth_grid_m": inf_grid,
            },
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )

    # 5. Negative target depth
    neg_grid = np.zeros((15, 15), dtype=np.float32)
    neg_grid[2, 2] = -0.05
    with pytest.raises(ValueError, match="negative"):
        generate_dataset_from_simulator(
            output_npz=tmp_path / "neg.npz",
            simulator_fn=lambda cs, rainfall_mm, steps=6: {
                "source": "SYNTHETIC_TEST_SIM",
                "is_demo": False,
                "final_depth_grid_m": neg_grid,
            },
            base_seeds=(1,),
            rainfall_levels_mm=(100.0,),
        )


def test_scenario_isolation_shared_group_ids_and_metadata(tmp_path: Path) -> None:
    cs1 = build_scenario_city_state(base_seed=42, rainfall_mm=100.0, intervention_plan=(("clean_drains", 2),))
    cs2 = build_scenario_city_state(base_seed=42, rainfall_mm=190.0, intervention_plan=())
    # Fresh independent city states: cs2 must not inherit cs1's interventions or water depth
    assert len(cs1.intervention_history) == 2
    assert len(cs2.intervention_history) == 0
    assert float(cs2.get_water_depth_matrix().max()) == 0.0
    # Same base_seed produces identical initial topology
    assert cs1.baseline_grid_snapshot == cs2.baseline_grid_snapshot

    npz_out = tmp_path / "synthetic_flood_dataset.npz"
    gen = generate_dataset_from_simulator(
        output_npz=npz_out,
        simulator_fn=_synthetic_mock_simulator,
        base_seeds=tuple(range(10, 22)),
        rainfall_levels_mm=(80.0, 145.0, 210.0),
        steps=6,
        dataset_version="synthetic-test-1.0",
        simulator_version="SYNTHETIC_TEST_SIM",
    )
    assert gen["sample_count"] == 36
    assert gen["unique_group_count"] == 12

    # Check exact scenario metadata fields
    meta = gen["metadata"]
    assert meta["steps"] == 6
    assert len(meta["scenarios"]) == 36
    s0 = meta["scenarios"][0]
    for req in ("city_seed", "group_id", "rainfall_mm", "interventions", "steps", "simulator_version"):
        assert req in s0
    # All 3 rainfall variants of seed 10 share group_id 'city_seed_0010'
    assert [sc["group_id"] for sc in meta["scenarios"][:3]] == ["city_seed_0010"] * 3

    # Exact match with ai/inference.py build_model_input_tensor
    npz = np.load(npz_out, allow_pickle=False)
    default_plans = (
        (),
        (("clean_drains", 3),),
        (("build_retention_pond", 2),),
        (("raise_road", 2),),
        (("relocate_residents", 2),),
        (("clean_drains", 2), ("build_retention_pond", 1), ("raise_road", 1)),
    )
    sample_cs = build_scenario_city_state(
        base_seed=10,
        rainfall_mm=80.0,
        intervention_plan=default_plans[10 % len(default_plans)],
    )
    expected_tensor = build_model_input_tensor(sample_cs, rainfall_mm=80.0)[0]
    assert np.allclose(npz["inputs"][0], expected_tensor, atol=1e-6)

    # Validate & verify zero leakage
    report = validate_dataset_and_build_report(npz_out, min_samples=20)
    assert report["status"] == "VALIDATED"
    assert report["leakage"]["group_leakage_free"] is True
    assert report["leakage"]["topology_leakage_free"] is True

    # Verify split_dataset_by_group keeps all variants of each group together
    split = split_dataset_by_group(npz["inputs"], npz["targets"], npz["group_ids"], meta, seed=42)
    leak = verify_split_leakage(split)
    assert leak["group_leakage_free"] is True


def test_dry_run_mode_validates_without_writing_production_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    # Dry-run against demo stub blocks simulator cleanly without writing files
    res_demo = run_dataset_dry_run(simulator_fn=_demo_placeholder_stub)
    assert res_demo["dry_run"] is True
    assert res_demo["files_written"] is False
    assert res_demo["input_batch_shape"] == [6, 10, 15, 15]
    assert res_demo["input_dtype"] == "float32"
    assert res_demo["simulator_ready"] is False
    assert "DEMO_PLACEHOLDER" in (res_demo["blocker_reason"] or "")
    assert not (tmp_path / "data" / "flood_dataset.npz").exists()

    # Dry-run against integrated NUMERICAL_SIMULATOR_V1 reports simulator_ready=True without writing files
    res_real = run_dataset_dry_run(simulator_fn=run_flood_simulation)
    assert res_real["simulator_ready"] is True
    assert res_real["files_written"] is False


def test_missing_dataset_reports_pending_without_fake_data(tmp_path: Path) -> None:
    report = validate_dataset_and_build_report(tmp_path / "missing_dataset.npz")
    assert report["status"] == "PENDING_DATASET"
    assert report["statistics"] is None
    md = format_dataset_readiness_report(report)
    assert "PENDING_DATASET" in md
    assert "No fake flood-depth labels were generated" in md


def test_validation_rejects_corrupt_dtype_dims_nan_negative_and_metadata(tmp_path: Path) -> None:
    npz_out = tmp_path / "valid_syn.npz"
    generate_dataset_from_simulator(
        output_npz=npz_out,
        simulator_fn=_synthetic_mock_simulator,
        base_seeds=tuple(range(1, 7)),
        rainfall_levels_mm=(90.0, 150.0),
        steps=4,
    )
    valid_npz = np.load(npz_out, allow_pickle=False)
    valid_meta = json.loads(npz_out.with_suffix(".json").read_text(encoding="utf-8"))

    # 1. Wrong dtype (float64)
    p1 = tmp_path / "bad_dtype.npz"
    p1.with_suffix(".json").write_text(json.dumps(valid_meta), encoding="utf-8")
    np.savez(p1, inputs=valid_npz["inputs"].astype(np.float64), targets=valid_npz["targets"], group_ids=valid_npz["group_ids"])
    assert validate_dataset_and_build_report(p1, min_samples=6)["status"] == "FAILED_VALIDATION"

    # 2. Invalid dimensions (9 channels instead of 10)
    p2 = tmp_path / "bad_dims.npz"
    p2.with_suffix(".json").write_text(json.dumps(valid_meta), encoding="utf-8")
    np.savez(p2, inputs=valid_npz["inputs"][:, :9, :, :], targets=valid_npz["targets"], group_ids=valid_npz["group_ids"])
    assert validate_dataset_and_build_report(p2, min_samples=6)["status"] == "FAILED_VALIDATION"

    # 3. NaN target
    p3 = tmp_path / "nan_target.npz"
    p3.with_suffix(".json").write_text(json.dumps(valid_meta), encoding="utf-8")
    nan_t = valid_npz["targets"].copy()
    nan_t[0, 2, 2] = np.nan
    np.savez(p3, inputs=valid_npz["inputs"], targets=nan_t, group_ids=valid_npz["group_ids"])
    assert validate_dataset_and_build_report(p3, min_samples=6)["status"] == "FAILED_VALIDATION"

    # 4. Negative target depth
    p4 = tmp_path / "neg_target.npz"
    p4.with_suffix(".json").write_text(json.dumps(valid_meta), encoding="utf-8")
    neg_t = valid_npz["targets"].copy()
    neg_t[0, 1, 1] = -0.1
    np.savez(p4, inputs=valid_npz["inputs"], targets=neg_t, group_ids=valid_npz["group_ids"])
    assert validate_dataset_and_build_report(p4, min_samples=6)["status"] == "FAILED_VALIDATION"

    # 5. Incomplete metadata (missing simulator_version)
    p5 = tmp_path / "bad_meta.npz"
    bad_meta = dict(valid_meta)
    bad_meta.pop("simulator_version")
    p5.with_suffix(".json").write_text(json.dumps(bad_meta), encoding="utf-8")
    np.savez(p5, inputs=valid_npz["inputs"], targets=valid_npz["targets"], group_ids=valid_npz["group_ids"])
    assert validate_dataset_and_build_report(p5, min_samples=6)["status"] == "FAILED_VALIDATION"

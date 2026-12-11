"""Phase 3.6 Controlled Model Router for FLOODLINE AI.

Supports lazy, reversible model selection across:
- `simulator`: Authoritative 12-step hydrological solver (`NUMERICAL_SIMULATOR_V1`, default)
- `v2_1_general`: General 11-channel CNN V2.1 (ONNX Runtime preferred, PyTorch fallback)
- `v2_2_navapur`: Navapur fine-tuned 11-channel CNN V2.2 (ONNX Runtime preferred, PyTorch fallback)

Environment configuration:
    FLOODLINE_MODEL=simulator|v2_1_general|v2_2_navapur   (default: simulator)

Guarantees:
- Never mutates CityState, budget, rainfall, interventions, or save data.
- Never modifies or replaces `simulation/flood_engine.py` for storm execution / scoring.
- Never creates fake OpenVINO IR artifacts or silently fabricates CNN outputs when broken.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Optional
import numpy as np

from ai.encoding_v2_1 import encode_city_v2_1
from ai.flood_predictor_v2_1 import _build_v2_1_recommendations, _extract_main_and_reference_grids
from ai.inference import classify_risk_level, validate_prediction_output
from simulation.flood_engine import FLOOD_THRESHOLD_M, run_flood_simulation

MODEL_MODE_SIMULATOR = "simulator"
MODEL_MODE_V2_1 = "v2_1_general"
MODEL_MODE_V2_2 = "v2_2_navapur"

VALID_MODEL_MODES = (
    MODEL_MODE_SIMULATOR,
    MODEL_MODE_V2_1,
    MODEL_MODE_V2_2,
)

MODEL_MODE_LABELS = {
    MODEL_MODE_SIMULATOR: "Numerical Simulator",
    MODEL_MODE_V2_1: "General CNN V2.1",
    MODEL_MODE_V2_2: "Navapur CNN V2.2",
}

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_V2_1_ONNX = MODELS_DIR / "v2_1" / "flood_cnn_v2_1.onnx"
DEFAULT_V2_1_PTH = MODELS_DIR / "v2_1" / "flood_cnn_v2_1_best.pth"
DEFAULT_V2_2_ONNX = MODELS_DIR / "v2_2" / "flood_cnn_v2_2.onnx"
DEFAULT_V2_2_PTH = MODELS_DIR / "v2_2" / "flood_cnn_v2_2_best.pth"


class _LazyCNNRunner:
    """Lazy-loading ONNX/PyTorch runner for 11-channel V2.1/V2.2 CNN surrogates."""

    def __init__(
        self,
        mode: str,
        onnx_path: Optional[Path],
        pth_path: Optional[Path],
        display_name: str,
        version_tag: str,
    ) -> None:
        self.mode = mode
        self.onnx_path = Path(onnx_path) if onnx_path is not None else None
        self.pth_path = Path(pth_path) if pth_path is not None else None
        self.display_name = display_name
        self.version_tag = version_tag

        self._loaded = False
        self._runtime_backend: Optional[str] = None
        self._ort_session: Any = None
        self._ort_input_name: Optional[str] = None
        self._torch: Any = None
        self._torch_model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _load(self) -> None:
        if self._loaded:
            return

        errors: list[str] = []

        # 1. Prefer ONNX Runtime when available & artifact loads cleanly
        if self.onnx_path is not None:
            if not self.onnx_path.exists():
                errors.append(f"ONNX missing: {self.onnx_path}")
            else:
                try:
                    import onnx
                    import onnxruntime as ort

                    onnx.checker.check_model(onnx.load(str(self.onnx_path)))
                    sess = ort.InferenceSession(
                        str(self.onnx_path),
                        providers=["CPUExecutionProvider"],
                    )
                    self._ort_session = sess
                    self._ort_input_name = sess.get_inputs()[0].name
                    self._runtime_backend = "ONNX_RUNTIME"
                    self._loaded = True
                    return
                except Exception as exc:
                    errors.append(f"ONNX load failed ({type(exc).__name__}: {exc})")

        # 2. Compatible PyTorch fallback
        if self.pth_path is not None:
            if not self.pth_path.exists():
                errors.append(f"PyTorch checkpoint missing: {self.pth_path}")
            else:
                try:
                    import torch
                    from ai.flood_cnn_v2_1 import FloodCNNv2_1

                    model = FloodCNNv2_1(in_channels=11, hidden_channels=32)
                    state = torch.load(str(self.pth_path), map_location="cpu", weights_only=True)
                    model.load_state_dict(state)
                    model.eval()
                    self._torch = torch
                    self._torch_model = model
                    self._runtime_backend = "PYTORCH_CPU"
                    self._loaded = True
                    return
                except Exception as exc:
                    errors.append(f"PyTorch load failed ({type(exc).__name__}: {exc})")

        detail = "; ".join(errors) if errors else "No model artifact paths configured"
        raise RuntimeError(f"Failed to load {self.display_name}: {detail}")

    def _infer_raw(self, inputs: np.ndarray) -> np.ndarray:
        self._load()
        if self._runtime_backend == "ONNX_RUNTIME":
            return self._ort_session.run(None, {self._ort_input_name: inputs})[0]
        assert self._torch is not None and self._torch_model is not None
        with self._torch.no_grad():
            return self._torch_model(self._torch.from_numpy(inputs)).cpu().numpy()

    def predict(self, city_state: Any, rainfall_mm: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        meta_grid, ref_grid, districts = _extract_main_and_reference_grids(city_state)
        encoded = encode_city_v2_1(ref_grid, rainfall_mm)

        if encoded.shape != (11, 15, 15) or encoded.dtype != np.float32:
            raise RuntimeError(f"Invalid encoded input: {encoded.shape} {encoded.dtype}")
        if not np.all(encoded[5] == 0.0):
            raise RuntimeError("Contract violation: channel 5 must remain zero")

        inputs = np.ascontiguousarray(encoded[np.newaxis, ...], dtype=np.float32)
        inf_t0 = time.perf_counter()
        raw = np.asarray(self._infer_raw(inputs))
        inf_ms = (time.perf_counter() - inf_t0) * 1000.0

        if not np.issubdtype(raw.dtype, np.floating) or raw.shape != (1, 1, 15, 15):
            raise RuntimeError(f"Invalid {self.version_tag} output shape/dtype: {raw.shape} {raw.dtype}")

        depth_grid = raw[0, 0].astype(np.float32, copy=True)
        lake_mask = encoded[6] >= 0.5
        if not np.all(np.isfinite(depth_grid)):
            raise RuntimeError(f"Non-finite depth predictions from {self.display_name}")
        if np.any(depth_grid < 0.0):
            raise RuntimeError(f"Negative depth predictions from {self.display_name}")
        if np.any(depth_grid[lake_mask] != 0.0):
            raise RuntimeError(f"Non-zero prediction on water cells from {self.display_name}")

        if float(rainfall_mm) == 0.0:
            depth_grid.fill(0.0)

        backend_tag = "ONNX" if self._runtime_backend == "ONNX_RUNTIME" else "PYTORCH"
        source = f"{backend_tag}_{self.version_tag}"
        model_label = (
            f"{self.display_name} ({'ONNX Runtime' if self._runtime_backend == 'ONNX_RUNTIME' else 'PyTorch CPU'})"
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        return _assemble_contract_result(
            meta_grid=meta_grid,
            districts=districts,
            lake_mask=lake_mask,
            depth_grid=depth_grid,
            rainfall_mm=rainfall_mm,
            source=source,
            model_mode=self.mode,
            requested_mode=self.mode,
            model_name=model_label,
            runtime_backend=self._runtime_backend or "UNKNOWN",
            is_demo=False,
            fallback_used=False,
            fallback_reason=None,
            inference_ms=inf_ms,
            total_ms=total_ms,
        )


def _assemble_contract_result(
    meta_grid: list[list[dict[str, Any]]],
    districts: list[dict[str, Any]],
    lake_mask: np.ndarray,
    depth_grid: np.ndarray,
    rainfall_mm: float,
    source: str,
    model_mode: str,
    requested_mode: str,
    model_name: str,
    runtime_backend: str,
    is_demo: bool,
    fallback_used: bool,
    fallback_reason: Optional[str],
    inference_ms: float,
    total_ms: float,
    sim_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    risk_grid = np.clip(depth_grid / 1.25, 0.0, 1.0).astype(np.float32)
    land_mask = ~lake_mask
    flooded_mask = (depth_grid >= FLOOD_THRESHOLD_M) & land_mask

    vulnerable_candidates: list[dict[str, Any]] = []
    for r in range(15):
        for c in range(15):
            t = meta_grid[r][c]
            orig_type = str(t.get("original_tile_type", t.get("tile_type", "empty")))
            relocated = bool(t.get("residents_relocated", False))
            pop = int(t.get("population", 0))
            depth_val = float(depth_grid[r, c])
            risk_val = float(risk_grid[r, c])
            if orig_type in ("residential", "house", "road", "drainage", "drain") and risk_val >= 0.36:
                vulnerable_candidates.append(
                    {
                        "row": r,
                        "col": c,
                        "district_id": str(t.get("district_id", t.get("district", ""))),
                        "tile_type": orig_type,
                        "predicted_depth_m": round(depth_val, 2),
                        "risk_score": round(risk_val, 2),
                        "population_at_risk": 0 if relocated else pop,
                    }
                )

    district_risks: dict[str, dict[str, Any]] = {}
    for d in districts:
        did = d["id"]
        rs = d.get("row_start")
        re = d.get("row_end")
        if rs is not None and re is not None:
            coords = [(r, c) for r in range(rs, re + 1) for c in range(15)]
        else:
            coords = [
                (r, c)
                for r in range(15)
                for c in range(15)
                if str(meta_grid[r][c].get("district_id", meta_grid[r][c].get("district"))) == did
            ]
        land_risks = [float(risk_grid[r, c]) for r, c in coords if not lake_mask[r, c]]
        land_depths = [float(depth_grid[r, c]) for r, c in coords if not lake_mask[r, c]]
        mean_r = float(sum(land_risks) / max(1, len(land_risks)))
        mean_d = float(sum(land_depths) / max(1, len(land_depths)))
        max_d = float(max(land_depths)) if land_depths else 0.0
        district_risks[did] = {
            "risk_score": round(mean_r, 3),
            "level": classify_risk_level(mean_r),
            "mean_depth_m": round(mean_d, 2),
            "max_depth_m": round(max_d, 2),
        }

    vulnerable_candidates.sort(
        key=lambda item: (item["risk_score"], item["population_at_risk"], item["predicted_depth_m"]),
        reverse=True,
    )

    result: dict[str, Any] = {
        "source": source,
        "is_demo": is_demo,
        "model_name": model_name,
        "model_mode": model_mode,
        "requested_mode": requested_mode,
        "runtime_backend": runtime_backend,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "rainfall_mm": float(rainfall_mm),
        "depth_grid_m": depth_grid.astype(np.float32),
        "risk_grid": risk_grid.astype(np.float32),
        "district_risks": district_risks,
        "vulnerable_locations": vulnerable_candidates[:5],
        "recommendations": _build_v2_1_recommendations(meta_grid, risk_grid),
        "flooded_tiles": int(flooded_mask.sum()),
        "performance": {
            "inference_ms": round(inference_ms, 3),
            "total_ms": round(total_ms, 3),
        },
    }
    if sim_summary is not None:
        result["summary"] = sim_summary

    ok, reason = validate_prediction_output(result, grid_size=15)
    if not ok:
        raise RuntimeError(f"Router output contract check failed: {reason}")
    return result


_RUNNER_CACHE: dict[tuple[str, str, str], _LazyCNNRunner] = {}


def clear_router_cache() -> None:
    """Clear lazy-loaded model runners (intended for tests and clean resets)."""
    _RUNNER_CACHE.clear()


def is_model_loaded(mode: str) -> bool:
    """Return True if any runner for `mode` is currently loaded in memory."""
    return any(k[0] == mode and runner.is_loaded for k, runner in _RUNNER_CACHE.items())


def validate_model_mode(mode: str) -> str:
    """Validate and normalize a prediction mode string."""
    normalized = str(mode).strip().lower()
    if normalized not in VALID_MODEL_MODES:
        raise ValueError(
            f"Unsupported model mode {mode!r}; expected one of {', '.join(VALID_MODEL_MODES)}"
        )
    return normalized


def get_configured_model_mode(strict: bool = False) -> str:
    """Resolve `FLOODLINE_MODEL` environment variable, defaulting to `simulator`."""
    raw = os.environ.get("FLOODLINE_MODEL", "").strip()
    if not raw:
        return MODEL_MODE_SIMULATOR
    if strict:
        return validate_model_mode(raw)
    normalized = raw.lower()
    return normalized if normalized in VALID_MODEL_MODES else MODEL_MODE_SIMULATOR


def _default_artifacts_for_mode(mode: str) -> tuple[Path, Path, str, str]:
    if mode == MODEL_MODE_V2_1:
        return DEFAULT_V2_1_ONNX, DEFAULT_V2_1_PTH, "General CNN V2.1", "V2_1"
    if mode == MODEL_MODE_V2_2:
        return DEFAULT_V2_2_ONNX, DEFAULT_V2_2_PTH, "Navapur CNN V2.2", "V2_2"
    raise ValueError(f"No CNN artifacts defined for mode={mode!r}")


def _get_lazy_runner(
    mode: str,
    onnx_path: Optional[str | Path] = None,
    pth_path: Optional[str | Path] = None,
) -> _LazyCNNRunner:
    default_onnx, default_pth, display_name, version_tag = _default_artifacts_for_mode(mode)
    resolved_onnx = Path(onnx_path) if onnx_path is not None else default_onnx
    resolved_pth = Path(pth_path) if pth_path is not None else default_pth
    key = (mode, str(resolved_onnx), str(resolved_pth))
    if key not in _RUNNER_CACHE:
        _RUNNER_CACHE[key] = _LazyCNNRunner(
            mode=mode,
            onnx_path=resolved_onnx,
            pth_path=resolved_pth,
            display_name=display_name,
            version_tag=version_tag,
        )
    return _RUNNER_CACHE[key]


def _run_simulator_prediction(
    city_state: Any,
    rainfall_mm: float,
    steps: int = 12,
    requested_mode: str = MODEL_MODE_SIMULATOR,
    fallback_used: bool = False,
    fallback_reason: Optional[str] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta_grid, ref_grid, districts = _extract_main_and_reference_grids(city_state)
    lake_mask = np.array([[cell["tile_type"] == "lake" for cell in row] for row in ref_grid], dtype=bool)

    sim_t0 = time.perf_counter()
    sim = run_flood_simulation(city_state, rainfall_mm=float(rainfall_mm), steps=steps)
    sim_ms = (time.perf_counter() - sim_t0) * 1000.0
    depth_grid = np.asarray(sim["final_depth_grid_m"], dtype=np.float32)

    model_name = (
        f"Numerical Simulator V1 (Fallback: {MODEL_MODE_LABELS.get(requested_mode, requested_mode)} unavailable)"
        if fallback_used
        else "Numerical Simulator V1 (Authoritative 3h Solver)"
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    return _assemble_contract_result(
        meta_grid=meta_grid,
        districts=districts,
        lake_mask=lake_mask,
        depth_grid=depth_grid,
        rainfall_mm=rainfall_mm,
        source=str(sim.get("source", "NUMERICAL_SIMULATOR_V1")),
        model_mode=MODEL_MODE_SIMULATOR,
        requested_mode=requested_mode,
        model_name=model_name,
        runtime_backend="NUMERICAL_SOLVER_V1",
        is_demo=bool(sim.get("is_demo", False)),
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        inference_ms=sim_ms,
        total_ms=total_ms,
        sim_summary=sim.get("summary"),
    )


def predict_with_model_mode(
    city_state: Any,
    rainfall_mm: float,
    mode: Optional[str] = None,
    onnx_path: Optional[str | Path] = None,
    pth_path: Optional[str | Path] = None,
    fallback_on_error: bool = True,
) -> dict[str, Any]:
    """Run flood prediction using the configured or requested model mode.

    Defaults to `simulator` (`FLOODLINE_MODEL` when set). If CNN artifacts are
    missing or corrupted and `fallback_on_error=True`, visibly falls back to
    the authoritative numerical simulator rather than presenting a fake CNN result.
    """
    active_mode = validate_model_mode(mode) if mode is not None else get_configured_model_mode(strict=True)
    if active_mode == MODEL_MODE_SIMULATOR:
        return _run_simulator_prediction(city_state, rainfall_mm)

    try:
        runner = _get_lazy_runner(active_mode, onnx_path=onnx_path, pth_path=pth_path)
        return runner.predict(city_state, rainfall_mm)
    except Exception as exc:
        if not fallback_on_error:
            raise
        reason = f"{MODEL_MODE_LABELS[active_mode]} unavailable ({type(exc).__name__}: {exc})"
        return _run_simulator_prediction(
            city_state,
            rainfall_mm,
            requested_mode=active_mode,
            fallback_used=True,
            fallback_reason=reason,
        )


def compare_model_with_simulator(
    city_state: Any,
    rainfall_mm: float,
    mode: Optional[str] = None,
    onnx_path: Optional[str | Path] = None,
    pth_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run active model prediction alongside authoritative numerical simulator."""
    selected_mode = validate_model_mode(mode) if mode is not None else get_configured_model_mode(strict=True)
    sim_pred = _run_simulator_prediction(city_state, rainfall_mm)
    if selected_mode == MODEL_MODE_SIMULATOR:
        active_pred = sim_pred
    else:
        active_pred = predict_with_model_mode(
            city_state,
            rainfall_mm,
            mode=selected_mode,
            onnx_path=onnx_path,
            pth_path=pth_path,
            fallback_on_error=True,
        )

    sim_depth = np.asarray(sim_pred["depth_grid_m"], dtype=np.float32)
    act_depth = np.asarray(active_pred["depth_grid_m"], dtype=np.float32)
    _, ref_grid, _ = _extract_main_and_reference_grids(city_state)
    land_mask = np.array([[cell["tile_type"] != "lake" for cell in row] for row in ref_grid], dtype=bool)
    diff = np.abs(act_depth - sim_depth)[land_mask]

    return {
        "requested_mode": selected_mode,
        "active_mode": active_pred["model_mode"],
        "simulator": sim_pred,
        "active": active_pred,
        "mae_vs_sim_mm": round(float(diff.mean()) * 1000.0, 2),
        "max_diff_vs_sim_mm": round(float(diff.max()) * 1000.0, 2),
        "sim_flooded_tiles": int(sim_pred.get("flooded_tiles", 0)),
        "active_flooded_tiles": int(active_pred.get("flooded_tiles", 0)),
    }

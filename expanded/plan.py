"""Deterministic, resumable scenario plan for the expanded dataset.

The plan is a pure function of the target size, so stage 1 (20k) is an exact prefix
of stage 3 (100k). That makes generation resumable: a shard is either complete on
disk or regenerated, never partially trusted.

Split assignment is a pure function of (terrain_family, city_family), so baseline
and intervention variants of the same city/terrain always land in the same
partition and cannot leak across splits.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Family partitions (assigned before any scenario exists)
# ---------------------------------------------------------------------------
TRAIN_TERRAIN = list(range(0, 8))
VAL_TERRAIN = [8, 9]
TEST_TERRAIN = [10, 11]

TRAIN_CITY = list(range(0, 42))
VAL_CITY = list(range(42, 51))
TEST_CITY = list(range(51, 60))

# Sub-populations give clean "unseen terrain" and "unseen layout" reporting.
TRAIN_SUBS = ["train"]
VAL_SUBS = ["val_unseen", "val_terrain_only", "val_city_only"]
TEST_SUBS = ["test_unseen", "test_terrain_only", "test_city_only"]

INTERVENTIONS = ["clean_drain", "retention_pond", "raise_road", "relocate_residents"]
INTERVENTION_CODES = {name: index + 1 for index, name in enumerate(INTERVENTIONS)}

# Rainfall sampling design. Every partition uses the same sampler, so difficulty
# is not systematically different between train and test.
RAINFALL_BANDS = [
    ("dry", 0.0, 0.0, 0.05),
    ("light", 1.0, 100.0, 0.14),
    ("moderate", 100.0, 250.0, 0.20),
    ("heavy", 250.0, 450.0, 0.19),
    ("near_threshold", 380.0, 560.0, 0.15),
    ("severe", 450.0, 700.0, 0.15),
    ("extreme", 700.0, 1000.0, 0.12),
]

INTERVENTION_COUNTS = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6]

BLOCK_SIZE = 100
SPLIT_PER_BLOCK = (70, 15, 15)


def split_for(terrain_id: int, city_id: int) -> str:
    """Partition and sub-population for a family pair."""
    if terrain_id in TEST_TERRAIN or city_id in TEST_CITY:
        if terrain_id in TEST_TERRAIN and city_id in TEST_CITY:
            return "test_unseen"
        if terrain_id in TEST_TERRAIN:
            return "test_terrain_only"
        return "test_city_only"
    if terrain_id in VAL_TERRAIN or city_id in VAL_CITY:
        if terrain_id in VAL_TERRAIN and city_id in VAL_CITY:
            return "val_unseen"
        if terrain_id in VAL_TERRAIN:
            return "val_terrain_only"
        return "val_city_only"
    return "train"


PARTITION_OF = {name: ("test" if name.startswith("test")
                       else "val" if name.startswith("val") else "train")
                for name in TRAIN_SUBS + VAL_SUBS + TEST_SUBS}


def _families_for(split_name: str):
    """Terrain and city families to draw from for one sub-population."""
    if split_name == "train":
        return TRAIN_TERRAIN, TRAIN_CITY
    if split_name == "val_unseen":
        return VAL_TERRAIN, VAL_CITY
    if split_name == "val_terrain_only":
        return VAL_TERRAIN, TRAIN_CITY
    if split_name == "val_city_only":
        return TRAIN_TERRAIN, VAL_CITY
    if split_name == "test_unseen":
        return TEST_TERRAIN, TEST_CITY
    if split_name == "test_terrain_only":
        return TEST_TERRAIN, TRAIN_CITY
    if split_name == "test_city_only":
        return TRAIN_TERRAIN, TEST_CITY
    raise ValueError(split_name)


def load_historical_windows() -> list[dict]:
    """Verified ERA5 3-hour windows (reanalysis estimates, not observations).

    These are the disjoint 3-hour totals already audited in
    ``results/phase2_v1/windows.csv``. Daily station totals are deliberately not
    used, and the suspect station entries are not used at all.
    """
    path = ROOT / "results" / "phase2_v1" / "windows.csv"
    if not path.exists():
        return []
    windows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("model") != "era5":
                continue
            try:
                mm = float(row["mm"])
            except (TypeError, ValueError):
                continue
            if not 0.0 <= mm <= 1000.0:
                continue
            windows.append({
                "rainfall_mm": mm,
                "source": "historical_reanalysis",
                "event": row["event"],
                "start_utc": row["start_utc"],
                "end_utc": row["end_utc"],
            })
    return windows


HISTORICAL_WINDOWS = load_historical_windows()


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def _band_for(index: int, rng_value: int) -> tuple[str, float]:
    """Pick a rainfall band and value deterministically from the row index."""
    total = sum(band[3] for band in RAINFALL_BANDS)
    target = (rng_value % 1_000_000) / 1_000_000.0 * total
    cumulative = 0.0
    for name, low, high, weight in RAINFALL_BANDS:
        cumulative += weight
        if target <= cumulative:
            if high <= low:
                return name, low
            fraction = (rng_value // 1_000_000 % 10_000) / 10_000.0
            return name, round(low + fraction * (high - low), 2)
    name, low, high, _ = RAINFALL_BANDS[-1]
    return name, round(high, 2)


def build_row(split_name: str, index: int) -> dict:
    """One planned scenario (before intervention placement)."""
    terrain_families, city_families = _families_for(split_name)
    seed = _splitmix64(index * 2_654_435_761 + 0x5DEECE66D)
    local = seed

    terrain_id = terrain_families[local % len(terrain_families)]
    local //= len(terrain_families)
    city_id = city_families[local % len(city_families)]
    local //= len(city_families)

    # 4% of rows use a verified historical reanalysis 3-hour window.
    use_historical = bool(HISTORICAL_WINDOWS) and (seed % 25 == 0)
    if use_historical:
        window = HISTORICAL_WINDOWS[(seed >> 8) % len(HISTORICAL_WINDOWS)]
        rainfall_mm = window["rainfall_mm"]
        rainfall_source = window["source"]
        band = "historical_reanalysis"
        provenance = {"event": window["event"], "start_utc": window["start_utc"],
                      "end_utc": window["end_utc"]}
    else:
        band, rainfall_mm = _band_for(index, seed >> 16)
        rainfall_source = "synthetic"
        provenance = {}

    n_interventions = INTERVENTION_COUNTS[(seed >> 32) % len(INTERVENTION_COUNTS)]
    wet = (seed >> 44) % 100 < 20
    antecedent_mm = round(5.0 + ((seed >> 48) % 550) / 10.0, 1) if wet else 0.0

    return {
        "index": index,
        "split": split_name,
        "partition": PARTITION_OF[split_name],
        "terrain_id": terrain_id,
        "city_id": city_id,
        "rainfall_mm": rainfall_mm,
        "rainfall_band": band,
        "rainfall_source": rainfall_source,
        "historical": provenance,
        "n_interventions": n_interventions,
        "antecedent_mm": antecedent_mm,
        "scenario_seed": seed % (2 ** 31),
    }


def build_plan(target: int) -> list[dict]:
    """Full deterministic plan for ``target`` rows (multiple of BLOCK_SIZE)."""
    if target % BLOCK_SIZE:
        raise ValueError(f"target must be a multiple of {BLOCK_SIZE}")
    plan: list[dict] = []
    counters = {"train": 0, "val": 0, "test": 0}
    blocks = target // BLOCK_SIZE
    for block in range(blocks):
        for split_name, count in zip(("train", "val", "test"), SPLIT_PER_BLOCK):
            subs = {"train": TRAIN_SUBS, "val": VAL_SUBS, "test": TEST_SUBS}[split_name]
            for _ in range(count):
                index = counters[split_name]
                sub = subs[index % len(subs)]
                row = build_row(sub, index)
                row["block"] = block
                plan.append(row)
                counters[split_name] += 1
    return plan


def summarize(plan: list[dict]) -> dict:
    counts: dict[str, int] = {}
    subs: dict[str, int] = {}
    terrain: set[int] = set()
    city: set[int] = set()
    bands: dict[str, int] = {}
    sources: dict[str, int] = {}
    interventions = 0
    wet = 0
    for row in plan:
        counts[row["partition"]] = counts.get(row["partition"], 0) + 1
        subs[row["split"]] = subs.get(row["split"], 0) + 1
        terrain.add(row["terrain_id"])
        city.add(row["city_id"])
        bands[row["rainfall_band"]] = bands.get(row["rainfall_band"], 0) + 1
        sources[row["rainfall_source"]] = sources.get(row["rainfall_source"], 0) + 1
        interventions += row["n_interventions"]
        wet += 1 if row["antecedent_mm"] > 0 else 0
    return {
        "rows": len(plan),
        "split_counts": counts,
        "subpopulation_counts": subs,
        "terrain_families": sorted(terrain),
        "city_families": sorted(city),
        "rainfall_bands": bands,
        "rainfall_sources": sources,
        "mean_interventions": interventions / max(len(plan), 1),
        "wet_initial_fraction": wet / max(len(plan), 1),
    }

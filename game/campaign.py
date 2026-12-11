"""Strategy Campaign & Mission Progression engine for FLOODLINE AI (Phase 4.6).

Uses the authoritative numerical flood simulator (`run_flood_simulation`) strictly
for baseline impact estimation, household protection rates, and mission medals.
AI CNN predictions remain advisory and never determine campaign medals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional

from game.game_state import CityState
from game.settings import DATA_DIR
from simulation.flood_engine import run_flood_simulation

CAMPAIGN_MISSIONS_FILE = DATA_DIR / "campaign_missions.json"
CAMPAIGN_PROGRESS_FILE = DATA_DIR / "campaign_progress.json"

MEDAL_NONE = "NONE"
MEDAL_FAILED = "FAILED"
MEDAL_BRONZE = "BRONZE"
MEDAL_SILVER = "SILVER"
MEDAL_GOLD = "GOLD"
MEDAL_PRACTICE = "PRACTICE"
MEDAL_CHALLENGE = "CHALLENGE"
MEDAL_UNSCORED = "UNSCORED"

PASSING_MEDALS = {MEDAL_BRONZE, MEDAL_SILVER, MEDAL_GOLD}
MEDAL_RANK = {
    MEDAL_NONE: 0,
    MEDAL_FAILED: 0,
    MEDAL_BRONZE: 1,
    MEDAL_SILVER: 2,
    MEDAL_GOLD: 3,
}


@dataclass(frozen=True)
class MedalThresholds:
    bronze_pct: float
    silver_pct: float
    gold_pct: float

    def classify(self, protection_rate: float) -> str:
        if protection_rate >= self.gold_pct:
            return MEDAL_GOLD
        if protection_rate >= self.silver_pct:
            return MEDAL_SILVER
        if protection_rate >= self.bronze_pct:
            return MEDAL_BRONZE
        return MEDAL_FAILED


@dataclass(frozen=True)
class CampaignMission:
    id: str
    order: int
    title: str
    short_title: str
    subtitle: str
    rainfall_mm: float
    budget_lakhs: int
    scored: bool
    custom_rainfall: bool
    requires_completed_ids: tuple[str, ...]
    objective: str
    medals: Optional[MedalThresholds] = None
    medal_note: str = ""
    min_rainfall_mm: float = 100.0
    max_rainfall_mm: float = 600.0


@dataclass
class MissionProgressRecord:
    best_medal: str = MEDAL_NONE
    best_protection_rate: float = 0.0
    best_households_protected: int = 0
    attempts: int = 0
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_medal": self.best_medal,
            "best_protection_rate": round(float(self.best_protection_rate), 2),
            "best_households_protected": int(self.best_households_protected),
            "attempts": int(self.attempts),
            "completed": bool(self.completed),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MissionProgressRecord":
        if not isinstance(raw, dict):
            return cls()
        medal = str(raw.get("best_medal", MEDAL_NONE)).upper()
        if medal not in MEDAL_RANK:
            medal = MEDAL_NONE
        completed = bool(raw.get("completed", medal in PASSING_MEDALS))
        return cls(
            best_medal=medal,
            best_protection_rate=max(0.0, float(raw.get("best_protection_rate", 0.0))),
            best_households_protected=max(0, int(raw.get("best_households_protected", 0))),
            attempts=max(0, int(raw.get("attempts", 0))),
            completed=completed or (medal in PASSING_MEDALS),
        )


def load_campaign_missions(path: Path | None = None) -> list[CampaignMission]:
    target = path if path is not None else CAMPAIGN_MISSIONS_FILE
    with open(target, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    missions: list[CampaignMission] = []
    for item in raw["missions"]:
        medals_raw = item.get("medals")
        medals = (
            MedalThresholds(
                bronze_pct=float(medals_raw["bronze_pct"]),
                silver_pct=float(medals_raw["silver_pct"]),
                gold_pct=float(medals_raw["gold_pct"]),
            )
            if isinstance(medals_raw, dict)
            else None
        )
        missions.append(
            CampaignMission(
                id=str(item["id"]),
                order=int(item["order"]),
                title=str(item["title"]),
                short_title=str(item.get("short_title", item["title"])),
                subtitle=str(item["subtitle"]),
                rainfall_mm=float(item["rainfall_mm"]),
                budget_lakhs=int(item["budget_lakhs"]),
                scored=bool(item.get("scored", True)),
                custom_rainfall=bool(item.get("custom_rainfall", False)),
                requires_completed_ids=tuple(str(x) for x in item.get("requires_completed_ids", [])),
                objective=str(item["objective"]),
                medals=medals,
                medal_note=str(item.get("medal_note", "")),
                min_rainfall_mm=float(item.get("min_rainfall_mm", 100.0)),
                max_rainfall_mm=float(item.get("max_rainfall_mm", 600.0)),
            )
        )
    missions.sort(key=lambda m: m.order)
    return missions


class CampaignManager:
    """Manages campaign mission configs, authoritative baselines, medals, and progress persistence."""

    def __init__(
        self,
        missions_path: Path | None = None,
        progress_path: Path | None = None,
    ) -> None:
        self.missions_path = missions_path
        self.progress_path = progress_path
        self.missions: list[CampaignMission] = load_campaign_missions(missions_path)
        self._mission_map: dict[str, CampaignMission] = {m.id: m for m in self.missions}
        self._baseline_cache: dict[tuple[str, float], dict[str, Any]] = {}

        self.progress: dict[str, MissionProgressRecord] = {}
        self.practice_runs: int = 0
        self.challenge_runs: int = 0
        self.challenge_last_rainfall_mm: float = 350.0
        self.load_progress()

    def _resolved_progress_path(self) -> Path:
        return self.progress_path if self.progress_path is not None else CAMPAIGN_PROGRESS_FILE

    def load_progress(self) -> None:
        self.progress = {m.id: MissionProgressRecord() for m in self.missions if m.scored}
        self.practice_runs = 0
        self.challenge_runs = 0
        self.challenge_last_rainfall_mm = 350.0

        target = self._resolved_progress_path()
        if not target.exists():
            return
        try:
            with open(target, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        raw_missions = raw.get("missions", {})
        if isinstance(raw_missions, dict):
            for mid in list(self.progress.keys()):
                if mid in raw_missions:
                    self.progress[mid] = MissionProgressRecord.from_dict(raw_missions[mid])
        self.practice_runs = max(0, int(raw.get("practice_runs", 0)))
        self.challenge_runs = max(0, int(raw.get("challenge_runs", 0)))
        rain = float(raw.get("challenge_last_rainfall_mm", 350.0))
        self.challenge_last_rainfall_mm = max(100.0, min(600.0, rain))

    def save_progress(self) -> bool:
        target = self._resolved_progress_path()
        payload = {
            "schema_version": "4.6",
            "missions": {mid: rec.to_dict() for mid, rec in self.progress.items()},
            "practice_runs": int(self.practice_runs),
            "challenge_runs": int(self.challenge_runs),
            "challenge_last_rainfall_mm": float(self.challenge_last_rainfall_mm),
        }
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            return True
        except OSError:
            return False

    def reset_progress(self) -> None:
        self.progress = {m.id: MissionProgressRecord() for m in self.missions if m.scored}
        self.practice_runs = 0
        self.challenge_runs = 0
        self.challenge_last_rainfall_mm = 350.0
        self.save_progress()

    def get_mission(self, mission_id: str) -> Optional[CampaignMission]:
        return self._mission_map.get(mission_id)

    def get_mission_record(self, mission_id: str) -> MissionProgressRecord:
        return self.progress.get(mission_id, MissionProgressRecord())

    def is_mission_unlocked(self, mission_id: str) -> bool:
        mission = self.get_mission(mission_id)
        if mission is None:
            return False
        for req_id in mission.requires_completed_ids:
            rec = self.progress.get(req_id)
            if rec is None or not rec.completed:
                return False
        return True

    def is_challenge_unlocked(self) -> bool:
        return self.is_mission_unlocked("challenge")

    def get_next_mission_id(self, current_mission_id: Optional[str]) -> Optional[str]:
        if current_mission_id is None:
            return "mission_1"
        mission = self.get_mission(current_mission_id)
        if mission is None:
            return None
        ordered = sorted(self.missions, key=lambda m: m.order)
        for idx, m in enumerate(ordered):
            if m.id == current_mission_id and idx + 1 < len(ordered):
                candidate = ordered[idx + 1]
                if self.is_mission_unlocked(candidate.id):
                    return candidate.id
                return None
        return None

    def compute_baseline_metrics(
        self,
        mission_id: Optional[str],
        rainfall_mm: float,
        city_state: Optional[CityState] = None,
    ) -> dict[str, Any]:
        """Run authoritative numerical simulator on baseline unprepared city."""
        cache_key = (str(mission_id or "freeplay"), round(float(rainfall_mm), 2))
        if city_state is None and cache_key in self._baseline_cache:
            return dict(self._baseline_cache[cache_key])

        base_dict = (
            city_state.to_baseline_city_state_dict()
            if city_state is not None
            else CityState().to_baseline_city_state_dict()
        )
        base_dict["rainfall_mm"] = float(rainfall_mm)
        sim = run_flood_simulation(base_dict, rainfall_mm=float(rainfall_mm), steps=12)
        summary = dict(sim["summary"])
        result = {
            "rainfall_mm": float(rainfall_mm),
            "baseline_affected_households": int(summary["households_affected"]),
            "baseline_flooded_tiles": int(summary["flooded_tiles"]),
            "baseline_flooded_buildings": int(summary["flooded_buildings"]),
            "baseline_flooded_roads": int(summary["flooded_roads"]),
            "baseline_resilience_score": int(summary["resilience_score"]),
            "baseline_district_metrics": summary.get("district_metrics", {}),
            "source": str(sim.get("source", "NUMERICAL_SIMULATOR_V1")),
        }
        if city_state is None:
            self._baseline_cache[cache_key] = dict(result)
        return result

    def evaluate_mission_outcome(
        self,
        mission_id: Optional[str],
        city_state: CityState,
        prepared_summary: dict[str, Any],
        baseline_metrics: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Compute official simulator household protection & mission medal without double counting."""
        mission = self.get_mission(mission_id) if mission_id else None
        base = baseline_metrics or self.compute_baseline_metrics(
            mission_id,
            city_state.rainfall_mm,
            city_state=city_state,
        )

        baseline_hh = int(base["baseline_affected_households"])
        prepared_hh = int(prepared_summary["households_affected"])
        households_protected = baseline_hh - prepared_hh
        zero_baseline = baseline_hh <= 0
        if zero_baseline:
            protection_rate = 0.0
        else:
            protection_rate = round((households_protected / float(baseline_hh)) * 100.0, 2)

        # Relocated households computed strictly from residential tile flag (not double-counted as flooded homes)
        relocated_hh = sum(
            int(t.households)
            for row in city_state.grid
            for t in row
            if t.tile_type == "residential" and t.residents_relocated
        )

        flooded_homes = int(prepared_summary["flooded_buildings"])
        flooded_roads = int(prepared_summary["flooded_roads"])
        flooded_tiles = int(prepared_summary["flooded_tiles"])
        base_flooded_tiles = int(base["baseline_flooded_tiles"])
        physical_tiles_reduced = base_flooded_tiles - flooded_tiles
        resilience_score = int(prepared_summary["resilience_score"])

        ledger = city_state.get_protection_ledger()
        spent_lakhs = int(ledger["total_spent_lakhs"])
        remaining_lakhs = int(ledger["remaining_budget_lakhs"])

        if mission is None:
            medal = MEDAL_UNSCORED
            scored = False
            passed = True
        elif not mission.scored:
            medal = MEDAL_PRACTICE if mission.id == "practice" else MEDAL_CHALLENGE
            scored = False
            passed = True
        elif zero_baseline:
            medal = MEDAL_UNSCORED
            scored = False
            passed = False
        else:
            thresholds = mission.medals or MedalThresholds(bronze_pct=5.0, silver_pct=15.0, gold_pct=30.0)
            medal = thresholds.classify(max(0.0, protection_rate))
            scored = True
            passed = medal in PASSING_MEDALS

        # Remaining risk breakdown strictly from numerical district metrics
        dm = prepared_summary.get("district_metrics", {})
        worst_district = "None"
        worst_hh = -1
        for did, info in dm.items():
            hh_val = int((info or {}).get("households_affected", 0))
            if hh_val > worst_hh:
                worst_hh = hh_val
                worst_district = did

        if zero_baseline:
            remaining_risks = f"Baseline storm ({city_state.rainfall_mm:.0f} mm) causes 0 household flooding; no artificial medal awarded."
        elif prepared_hh == 0:
            remaining_risks = f"Zero active households flooded; {flooded_roads} road tile(s) remain submerged >= 0.45 m."
        else:
            remaining_risks = (
                f"{prepared_hh:,} households still exposed (highest in {worst_district}: {max(0, worst_hh):,} homes); "
                f"{flooded_roads} flooded road(s)."
            )

        if mission is not None and mission.id == "practice":
            feedback = (
                "Practice drill complete. Use Clean Drains, Retention Ponds, Raised Roads, and Relocate Residents "
                "when facing scored Mission 1 (300 mm) through Mission 3 (600 mm)."
            )
        elif zero_baseline:
            feedback = "Zero baseline household exposure at this rainfall; increase rainfall for a scored protection challenge."
        elif medal == MEDAL_GOLD:
            feedback = (
                f"Exemplary triage! Protected {households_protected:,} households ({protection_rate:.1f}%) "
                f"within ₹{spent_lakhs}L spent."
            )
        elif medal == MEDAL_SILVER:
            feedback = (
                f"Solid emergency response ({protection_rate:.1f}% protection). Targeting high-occupancy "
                f"low-lying homes could push toward Gold."
            )
        elif medal == MEDAL_BRONZE:
            feedback = (
                f"Minimum survival threshold met ({protection_rate:.1f}% protection), unlocking the next stage. "
                f"Consider re-balancing ₹{spent_lakhs}L for stronger household coverage."
            )
        elif medal == MEDAL_CHALLENGE:
            feedback = (
                f"Custom {city_state.rainfall_mm:.0f} mm challenge complete: protected {households_protected:,} "
                f"of {baseline_hh:,} baseline exposed households ({protection_rate:.1f}%)."
            )
        else:
            feedback = (
                f"Protection reached {protection_rate:.1f}% (below 5% Bronze threshold). Prioritize exposed residential "
                f"clusters and drainage bottlenecks within ₹{city_state.initial_budget_lakhs}L and retry."
            )

        return {
            "mission_id": mission.id if mission else None,
            "mission_title": mission.title if mission else city_state.active_mission_title,
            "scored": scored,
            "zero_baseline": zero_baseline,
            "medal": medal,
            "passed": passed,
            "medals": (
                {
                    "bronze_pct": mission.medals.bronze_pct,
                    "silver_pct": mission.medals.silver_pct,
                    "gold_pct": mission.medals.gold_pct,
                }
                if (mission and mission.medals)
                else None
            ),
            "baseline_affected_households": baseline_hh,
            "prepared_affected_households": prepared_hh,
            "households_protected": households_protected,
            "protection_rate": protection_rate,
            "relocated_households": relocated_hh,
            "flooded_homes": flooded_homes,
            "flooded_roads": flooded_roads,
            "flooded_tiles": flooded_tiles,
            "baseline_flooded_tiles": base_flooded_tiles,
            "physical_tiles_reduced": physical_tiles_reduced,
            "total_spent_lakhs": spent_lakhs,
            "remaining_budget_lakhs": remaining_lakhs,
            "resilience_score": resilience_score,
            "remaining_risks": remaining_risks,
            "commissioner_feedback": feedback,
            "source": str(prepared_summary.get("source", "NUMERICAL_SIMULATOR_V1")),
        }

    def record_mission_result(
        self,
        mission_id: Optional[str],
        evaluation: dict[str, Any],
        rainfall_mm: Optional[float] = None,
    ) -> bool:
        """Persist progression safely without ever erasing prior achievements on failure."""
        if not mission_id:
            return False
        mission = self.get_mission(mission_id)
        if mission is None:
            return False

        if mission.id == "practice":
            self.practice_runs += 1
            return self.save_progress()

        if mission.id == "challenge":
            self.challenge_runs += 1
            if rainfall_mm is not None:
                self.challenge_last_rainfall_mm = max(100.0, min(600.0, float(rainfall_mm)))
            return self.save_progress()

        if not evaluation.get("scored", False):
            return False

        rec = self.progress.setdefault(mission.id, MissionProgressRecord())
        rec.attempts += 1
        new_medal = str(evaluation.get("medal", MEDAL_FAILED)).upper()
        new_rate = max(0.0, float(evaluation.get("protection_rate", 0.0)))
        new_prot = max(0, int(evaluation.get("households_protected", 0)))

        # Never downgrade or erase previous best medal/stats when a retry fails
        if MEDAL_RANK.get(new_medal, 0) > MEDAL_RANK.get(rec.best_medal, 0):
            rec.best_medal = new_medal
        if new_rate > rec.best_protection_rate:
            rec.best_protection_rate = new_rate
        if new_prot > rec.best_households_protected:
            rec.best_households_protected = new_prot
        if new_medal in PASSING_MEDALS:
            rec.completed = True

        return self.save_progress()

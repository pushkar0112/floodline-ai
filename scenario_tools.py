"""Optional game actions backed by versioned development results."""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from advisor import recommend
from simulation.flood_engine import run_flood_simulation

ROOT = Path(__file__).resolve().parent


def historical_peak(event):
    with (ROOT/"results/phase2_v1/windows.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["event"]==event and r["model"]=="era5"]
    row = max(rows,key=lambda r:float(r["mm"]))
    mm = float(row["mm"])
    if not math.isfinite(mm) or not 0<=mm<=1000:
        raise ValueError("Historical forcing out of range")
    return mm, row["end_utc"]


def export_plan(city,rain,budget,predictor,source):
    ai_plan = recommend(city,rain,budget,predictor)
    greedy_plan = recommend(city,rain,budget,None,shortlist=None)
    def rank(plan):
        return (sum(a["avoided_exposure"] for a in plan),
                -sum(a["max_local_increase_mm"] for a in plan),
                sum(a["fewer_flooded"] for a in plan), -sum(a["cost"] for a in plan))
    actions = max([ai_plan,greedy_plan],key=rank)
    report = dict(source=source, rainfall_mm=rain,budget=budget,grid=city.export_grid(),
                  baseline=run_flood_simulation(city,rain)["summary"],recommendations=actions,
                  openvino_shortlist=ai_plan, exhaustive_single_action_greedy=greedy_plan)
    folder = ROOT/"results/scenario_reports"
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
    with path.open("x") as f:
        json.dump(report,f,indent=2)
    return actions,path

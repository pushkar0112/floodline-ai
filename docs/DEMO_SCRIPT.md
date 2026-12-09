# Five-minute demonstration script

Every number below was produced by `verify_demo_scenarios.py` and
`scenario_tools.export_plan` against the shipped model. Nothing is staged,
scripted or hand-edited. Re-run this file's numbers with:

```
.venv\Scripts\python verify_demo_scenarios.py
```

Fixed setup: `CityMap(seed=42)`, 15 × 15 grid, 210 land cells (15 lake cells
excluded), flood threshold 0.45 m, budget Rs. 50,000, backend OpenVINO FP32.
Grid origin on screen is (240, 76) with 40 px tiles, so tile `(x, y)` is clicked
at `(240 + 40x + 20, 76 + 40y + 20)`.

## Pre-flight (before the clock starts)

1. `run_demo.bat` (or `.venv\Scripts\python main.py`). Window title must show
   "T historical storm | A advise/export | G terrain".
2. Confirm the AI panel header reads **OpenVINO FP32 (4T)**. If it reads
   "Simulator fallback", stop and fix the model path — do not present the fallback
   as the Intel deployment.
3. Confirm the bottom bar says "CNN depth = simulator-trained estimate." Leave it
   visible for the whole demo.

## 0:00–0:25 — Frame the problem

Say: *"Bengaluru floods because a short storm overwhelms drainage and water has
nowhere to go. Our tool answers two questions fast: how deep will it get, and where
should a limited budget go? Two honest caveats first: the city on screen is
fictional, and the AI predicts a simulator, not the real world."*

Screen: leave at the default 600 mm.

## 0:25–0:55 — The stress case

Controls: none (startup state).

Expected on screen:
- Rainfall 600 mm / 3 h, MODIFIED CITY = original city (no interventions yet).
- Flooded **168 / 210** land cells, roads **72**, residents **3,161**,
  mean depth **0.510 m**, unflooded **20.0%**.
- AI inference time ~0.1–0.3 ms.

Say: *"That is 600 mm in three hours — a stress test, not a Bengaluru storm.
Most of the city is over 45 cm. The latency is under a third of a millisecond,
because the trained network has replaced the numerical solver."*

Press `F` twice (overlay off, then on) to show the depth map is the model output.

## 0:55–1:20 — Low rainfall, and the threshold effect

Controls: press `Down` five times, or drag the slider to 100 mm. Then `Up` four
times to 300 mm.

Expected:
- 100 mm → flooded **0**, mean depth **0.080 m**.
- 300 mm → flooded **0**, mean depth **0.252 m**.
- 600 mm → flooded **168**, mean depth **0.510 m**.

Say: *"Nothing crosses 45 cm at 300 mm, even though the city is already carrying
25 cm on average. Flood counts are threshold counts, so they move abruptly — that is
why we always quote mean depth next to them."*

## 1:20–1:55 — Interventions: what they do and what they do not

Controls: press `4` (Relocate Residents) → click tile **(6,0)** at pixel **(500, 96)**.
Then press `1` (Clean Stormwater Drains) → click tile **(1,0)** at pixel **(300, 96)**.

Expected: notifications "Applied …"; budget falls from Rs. 50,000 to Rs. 40,000
(Rs. 8,000 + Rs. 2,000). At 600 mm the panel shows residents **3,161 → 2,967**
(194 fewer exposed) while flooded cells stay **168** and mean depth stays
**0.510 m**.

Say: *"Relocation moves 194 residents out of harm. It does not remove one cubic
metre of water — the depths are unchanged, and we say so on the card."*

## 1:55–2:25 — Before / after and impact details

Controls: press `B` (view original city), then `B` again (view modified). Press `D`
for impact details, then `D` or `Esc` to close.

Expected: `B` swaps every number to the original city and back; the dashboard shows
`original → modified` for flooded cells, roads, buildings, residents, mean depth,
change, and the line "Synthetic simulator-trained estimates, not real-world
forecasts."

## 2:25–3:05 — Recommendation mode (the decision-support beat)

Controls: press `A`. Wait ~5–15 s (two searches run).

Expected notifications/report (`results/scenario_reports/*.json`):
- `clean_drain at (1,0) Rs. 2,000`
- `relocate_residents at (6,0) Rs. 8,000`
- Total exposure avoided **436**, one fewer flooded cell, largest local depth
  increase **+5.449 mm**.
- The report also contains the OpenVINO shortlist it rejected: `raise_road (4,3)`
  with the same 436 exposure benefit but a **+106.648 mm** local increase on a
  neighbouring tile.

Say: *"The search is budget-aware and simulator-verified. It also found a faster
sounding option — raising that road — and rejected it, because it pushes 107 mm of
water onto the neighbours. Both plans are in the JSON; we rank exposure first, then
the worst local increase."*

## 3:05–3:30 — Historical rainfall (the honesty beat)

Controls: press `T` twice.

Expected: rainfall jumps to **6.4 mm** ending **2022-09-06T14:00Z**, then **9.7 mm**
ending **2024-10-22T14:00Z**; flooded cells **0**; title bar shows the source and UTC
end time.

Say: *"These are real ERA5 reanalysis three-hour windows for a nearby grid point.
They are small — 6 to 10 mm. A station report for the same September event claims
131.6 mm in 24 hours, but NOAA flags that entry as suspect, condition 3, quality 2,
and we keep the flag. So: reanalysis is an estimate, the report is an observation
with a quality warning, and neither is a measured flood depth."*

## 3:30–3:55 — Geographic preview (clearly experimental)

Controls: press `G`, then `G` again.

Expected: 1000 × 340 image titled "Bellandur | 25 m cells | Mapzen terrain +
OpenStreetMap contributors", with "Offline terrain preview only. Not a live flood
forecast."

Say: *"This is the separate geography track: real terrain, real roads, real land
cover on a 750 m square. Our sensitivity runs put peak depth at 0.373 m at 50 m
resolution, 0.628 m at 25 m, and 0.168 m once we add a hypothetical 1 mm/h loss.
The label moves with our assumptions, which is exactly why we did not train V2."*

## 3:55–4:25 — Intel performance

Controls: none; point at the AI panel's millisecond figure.

Expected/quotable: FP32 batch-1, 4 threads, 500 timed calls after 50 warm-ups:
median **0.140 ms**, mean 0.164 ms, P95 0.298 ms, **6,117 inferences/s**;
8 threads was 0.196 ms; FP16 was 0.166 ms and is not the default; model size
**318.2 KiB**; 4-thread output is **bit-identical** to 8 threads.

Say: *"We tuned threads rather than trusting a default: four threads beat eight,
twenty and the throughput hint on this i7. We kept FP32 because FP16 was not faster
and introduced a 0.13 mm deviation. And to be fair: in our earlier benchmark ONNX
Runtime was faster than OpenVINO, so we do not claim otherwise."*

## 4:25–4:50 — Reset and close

Controls: press `R`, then `Y`.

Expected: budget Rs. 50,000, rainfall 600 mm, original city, notifications cleared,
panel shows 168/210 again.

Say: *"One key, one deterministic state. Everything you saw is reproducible from
the repo, including the exact numbers on this script."*

Close with the limitation, not the win: *"What we have is a fast, honest surrogate
of our own simulator and a decision tool that shows its own tradeoffs. What we do
not have is observed flood validation — that needs gauges, an outfall survey and a
measured footprint. That is the next milestone, not a claim we make today."*

## Fallback paths

| Problem during the demo | Do this |
|---|---|
| AI panel says "Simulator fallback" | Mention it honestly, and say inference is disabled; do not claim OpenVINO latency. Then fix the path after the demo. |
| `A` takes too long | Say "two searches: a shortlist and an exhaustive single-action baseline", then show the saved JSON instead. |
| `G` says "Terrain preview unavailable" | `results/bellandur_v1/geography.png` is missing; show `docs/DATA_PROVENANCE.md` instead, or skip to historical rainfall. |
| Pressing `T` reports unavailable | `results/phase2_v1/windows.csv` is missing; skip that beat, do not invent numbers. |
| Window too small / clipped | Do not resize; the layout is fixed at 1280 × 800. |

## Do not say

- "98.85% accurate flood prediction" — say "98.85% F1 against held-out simulator labels".
- "Validated", "real-time", "live forecast", "Bengaluru flood prediction".
- "OpenVINO is faster than ONNX Runtime".
- "The intervention reduces flooding" when the change is population exposure only.
- Any number that is not in `results/demo_scenarios.json`, `results/benchmark_v2.json`
  or a `results/scenario_reports/` file.

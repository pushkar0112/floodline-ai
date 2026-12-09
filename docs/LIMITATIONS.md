# Scientific limitations and explicit non-claims

This file exists so that no reviewer has to hunt for the caveats. If a claim is
not listed as supported here, treat it as unsupported.

## What the project does *not* claim

1. **Not a real-world flood forecast.** V1 predicts the output of
   `simulation/flood_engine.py` for a fictional city. The 98.85% F1 is agreement
   with that simulator on held-out random city layouts.
2. **No observed flood validation.** No measured flood depth or extent grid was
   acquired for the game city or for Bellandur. Nothing has been calibrated against
   observed inundation.
3. **No hydrological authority.** Drainage capacities, blockage fractions,
   infiltration and transfer fractions are game constants chosen for playability,
   not surveyed or fitted values.
4. **No real city geometry in the game.** The 15 × 15 city is procedural. The
   Bellandur raster is a *separate* experiment and is not the game map.
5. **No intervention efficacy claim for Bengaluru.** Intervention results describe
   the simulator's response inside the game, not measured outcomes of real drains,
   ponds, road raising or relocation.
6. **No global optimality.** The advisor is a two-round heuristic with a shortlist;
   it can miss plans that require a temporarily unfavourable first action.
7. **No speed claim over ONNX Runtime.** In the retained V1 benchmark ONNX Runtime
   was faster than OpenVINO at 8 threads.
8. **No uncertainty quantification.** Single deterministic output; no ensembles,
   conformal intervals or probabilistic bounds.

## Distinctions the application must keep visible

| Must not be conflated | Correct statement used in the app/docs |
|---|---|
| Simulator output vs observation | "Simulator-trained estimate, not a real-world forecast" |
| ERA5 reanalysis vs gauge observation | "ERA5 estimate … fictional city"; station reports flagged separately |
| Real terrain/roads vs game tiles | `G` overlay says "Offline terrain preview only. Not a live flood forecast." |
| Estimated infrastructure vs surveyed | Capacity/permeability are fictional game parameters |
| Relocation vs flood mitigation | Relocation "cuts exposure, not depth"; tile depth unchanged |
| Aggregate benefit vs local harm | Plan reports include `max_local_increase_mm` |
| Daily total vs 3-hour storm total | Only disjoint 3-hour sums are used; daily totals stay descriptive |
| Rainfall depth vs inundation depth | Slider is storm rainfall; panel shows inundation depth in metres |

## Known technical limitations

- **Fixed spatial template.** Roads, lakes and most terrain are shared across seeds,
  so the 500-city split is not 500 independent geographies.
- **Unidentifiable inputs.** Permeability and some land-use variation are not
  channels; different cities can encode identically.
- **Threshold granularity.** Flood counts jump: at 300 mm the model reports 0 cells
  ≥ 0.45 m while mean land depth is 0.252 m.
- **Dry-state only.** Wet initial conditions are rejected rather than supported,
  because V1 never saw them.
- **Uniform rainfall.** No spatial or temporal storm structure, no antecedent
  moisture, no outfall/tide boundary.
- **Lake handling.** Lakes are outlets (sinks) in V1 and ordinary surface cells in
  the V2 storage experiment — different physics, deliberately kept separate.
- **Model/simulator small disagreements.** At 600 mm on seed 42 the CNN reports 168
  flooded land cells and the simulator 167; one-cell differences are expected at
  the threshold and are reported, not smoothed away.
- **Suspect observations.** Two September-2022 and two October-2024 station entries
  are quality-flagged suspect (condition 3, quality 2). They are retained with
  flags, never used as labels, and never substituted for ERA5 values.

## Why V2 training was deferred

The V2 gate required: (a) more than one geographic footprint, (b) agreed label
physics, (c) an independent region or storm held out, and (d) ideally observed
depths. Only one 750 m footprint exists, and the sensitivity study shows the label
itself moves materially with grid resolution (0.373 m at 50 m vs 0.628 m at 25 m
maximum final depth), terrain product (0.558 m with Copernicus at 25 m) and
assumed losses (0.168 m with 1 mm/h loss). Training a surrogate on labels that are
unstable under documented modelling choices would produce confident-looking
predictions with no defensible target. The gate therefore stays closed; V1 remains
the deployed model and the geographic work remains an explicit sensitivity study.

## What would change this assessment

1. Timestamped gauge hyetographs for the pilot area plus a surveyed outfall stage.
2. An independent measured flood footprint (extent or depth) with matching time.
3. A second catchment or region with its own terrain, so a spatial holdout is real.
4. A calibrated drainage/infiltration model, or acceptance that the product is a
   scenario explorer rather than an estimator.

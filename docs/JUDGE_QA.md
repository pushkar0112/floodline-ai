# Judge Q&A — 34 likely technical questions

Answers are grounded in the shipped code and the reports in `results/`. Where the
honest answer is "no" or "we don't know", it says so; that is deliberate.

---

**1. What exactly does the neural network predict?**
A 15 × 15 grid of final water depth in metres at the end of a synthetic three-hour
storm, for a fictional city. It is a surrogate for `simulation/flood_engine.py`,
not a forecast of any real place.

**2. Then is 98.85% F1 real-world accuracy?**
No. It is agreement with held-out **simulator** labels on 750 unseen random city
layouts. Real-world forecasting accuracy is unknown because no observed flood depth
was used for validation. We state this in the README, model card, limitations and on
screen.

**3. How were the training labels produced?**
`simulation/flood_engine.py`: 3-hour storm split into 12 steps; rainfall added
uniformly; infiltration `rain × permeability × 0.35`; drainage
`(capacity/100) × (1 − blockage) × rate`; then a single downhill transfer per cell
towards the lowest of four neighbours; lakes act as sinks (their depth is forced to
zero).

**4. How do you know the model didn't just memorise the test set?**
The 5,000 samples are split by **city seed** into 3,500 / 750 / 750 with no seed
overlap, and the test rows are never used for model selection. That said, roads,
lakes and most terrain are shared across cities, so the effective spatial
independence is weaker than "500 cities" suggests — we disclose that.

**5. What is the worst-case error?**
Maximum absolute error 81.976 mm on the held-out set; median performance is much
tighter (MAE 5.872 mm, RMSE 9.369 mm). Errors grow with intensity: MAE 0.060, 4.161,
5.535, 8.174, 11.431 mm across the five rainfall bands.

**6. What baseline did you beat?**
Predicting a uniform depth equal to rainfall: that gives MAE 58.259 mm and IoU
0.7687, versus our 5.872 mm and 0.9773. The simulator itself remains the ground
truth; the network is only faster.

**7. Why is the model so small — 76,833 parameters?**
The input is 10 × 15 × 15 and the output is a smooth depth field. A small fully
convolutional network fits it in 75 s on CPU and runs in 0.14 ms, which is why the
demo can re-predict on every slider move. A large model would buy nothing here.

**8. Why OpenVINO specifically?**
The competition requires meaningful on-device Intel work and the demo machine is a
CPU-only i7. OpenVINO gives a compact FP32 IR, a latency performance hint and thread
control, and keeps inference well under a millisecond.

**9. Does OpenVINO beat ONNX Runtime?**
Not in our measurements. In the retained V1 benchmark at 8 threads, ONNX Runtime was
**faster** (median 0.148 ms) than OpenVINO (0.238 ms). We report that rather than
hide it. OpenVINO is still the deployment choice for IR size, thread control and
latency predictability.

**10. What did you tune on the Intel CPU?**
Thread count and performance hint. Four threads gave the best batch-1 median
(0.140 ms) versus 8 (0.196 ms), 14 (0.201 ms), 20 with THROUGHPUT (0.431 ms).
`FLOODLINE_OV_THREADS` overrides it. Critically, the 4-thread output is
**bit-identical** to 8 threads (max difference 0.0 m), so no reported number changed.

**11. Did you try FP16 or INT8?**
FP16 was generated as a separate IR: MAE 0.005871 m, max deviation 1.326e-4 m,
174 KiB, median 0.166 ms — not faster, so FP32 stays default. INT8 was not
attempted: NNCF is not installed and unvalidated quantisation would risk the
verified deployment for a 0.14 ms model.

**12. What happens if the model file is missing at demo time?**
`SimulatorPredictor` takes over with the same `predict()` contract and the panel
header changes to "Simulator fallback". The app does not crash, and the label
prevents us from passing off a simulator result as Intel inference. There is a test
for this path.

**13. What stops someone feeding real terrain into the model?**
`encode_city` divides elevation by 10 and requires values in `[0,1]`; it raises
rather than clips, so absolute DEM metres would fail loudly. The contract is
deliberately limited and documented in `docs/ARCHITECTURE.md`.

**14. Are wet initial conditions supported?**
No. V1 was trained on dry starts only, so `FloodPredictor.predict` rejects any city
with non-zero `water_level`. The demo's simulator supports initial depth, the CNN
does not, and the code enforces the distinction.

**15. Where does real data actually enter?**
Three places, all clearly labelled: (a) ERA5 reanalysis 3-hour rainfall as optional
presets for the fictional city; (b) NOAA station observations as quality-flagged
evidence; (c) real terrain, roads and land cover in the offline Bellandur
experiment. Game elevations, drainage, population and costs are fictional.

**16. Is the rainfall spatial or temporal?**
Neither: it is one total depth applied uniformly across the grid and spread over 12
sub-steps. That is a stated limitation, not an oversight.

**17. What is 0.45 m?**
A project-defined flood threshold for counting "flooded" tiles, matching the
simulator and the training labels. It is not a regulatory or life-safety standard.

**18. What does each intervention do to the physics?**
`clean_drain`: blockage → 0, capacity +20. `retention_pond`: permeability +0.4,
capacity +15. `raise_road`: elevation +0.5 m, capacity +10. `relocate_residents`:
population → 25%, **no** change to any water quantity — it changes exposure only.

**19. So raising a road can make things worse?**
Yes, and we show it. It raises one surface, so water moves to neighbours. Our own
recommendation search rejected `raise_road (4,3)` at 600 mm because it produced a
**+106.648 mm** local increase, even though its aggregate exposure benefit matched
the plan we kept.

**20. How does the recommendation search work?**
Two rounds. Round candidates are every legal (intervention, tile) pair; OpenVINO
scores each by (exposed residents, flooded cells, total depth, cost) and the best 8
are re-verified with the numerical simulator. Candidates that create a new threshold
crossing or deliver no benefit are rejected; the rest are ranked by
(exposure avoided per rupee, cells per rupee, −worst local increase). The budget
shrinks and the search repeats. A second, exhaustive single-action greedy baseline
runs too, and the better-ranked plan is exported.

**21. Is that globally optimal?**
No. It is a bounded greedy heuristic over two rounds, it can miss plans that need a
temporarily unfavourable first action, and the shortlist can exclude a good action.
We say "budget-aware, simulator-verified", never "optimal".

**22. Show a concrete result.**
At 600 mm, seed 42, Rs. 50,000: clean the drain at (1,0) for Rs. 2,000 and relocate
258→64 residents at (6,0) for Rs. 8,000. Total Rs. 10,000, exposure avoided 436,
one fewer flooded cell, largest local depth increase +5.449 mm.

**23. How do you handle downstream harm in the UI?**
Every action carries `max_local_increase_mm`, shown in the notification line and
written into the JSON report. Threshold-crossing actions are rejected outright.

**24. What is the Bellandur experiment, in one paragraph?**
A 750 m × 750 m square at 77.665 E, 12.927 N on EPSG:32643 grids at 50 m and 25 m,
built from Mapzen/AWS Terrarium and Copernicus GLO-30 terrain plus OpenStreetMap
vectors and ESA WorldCover. `simulation/storage_v2.py` runs a closed-boundary,
conservative surface-storage model with a volume ledger (residual < 6e-11 m³ across
6 runs) so every drop is accounted for. It is a sensitivity study, not an estimate
of what Bellandur actually flooded.

**25. What did the sensitivity study show?**
Peak final depth 0.373 m (50 m, 30 s), 0.628 m (25 m, 30 s), 0.558 m with Copernicus
terrain instead of Mapzen at 25 m, and 0.168 m when a hypothetical 1 mm/h
infiltration or drainage loss is added. An initial 20 mm antecedent depth gives
1.697 m. 14.4 mm of rain over 562,500 m² is 8,100 m³ of water.

**26. Why didn't you train V2 on that?**
Because the label moved with our own modelling choices by more than any plausible
model error, we had one footprint, no independent region, and no observed depths.
Training would have produced confident output with no defensible target. The gate
stays closed; that is a scientific decision, not a shortage of time.

**27. What would you need to make this operational?**
Timestamped gauge hyetographs for the pilot area, a surveyed outfall stage and drain
inventory, antecedent conditions, an independent measured flood footprint or depth
series, a second catchment for a real spatial holdout — and then calibration and
validation against observations.

**28. How is leakage prevented in the data split?**
Cities are assigned to splits by seed before any sample is generated, and the
generator asserts no seed appears in two splits. A June-2024 holdout and reserved
city seeds remain untouched. Any future split must also hold out overlapping time
windows, related forcing products and neighbouring regions together.

**29. Any privacy or security concerns?**
No personal data, no credentials in the repo, no runtime network access. Data
ingestion scripts hit public open-data endpoints only, and cached raw files keep
SHA-256 manifests. `.env` files are gitignored.

**30. How many tests, and what do they cover?**
48 passing. They cover the encoder contract, input guards (rainfall range, wet
state), the simulator fallback, advisor budget and tradeoff rules, historical
3-hour windows, dataset split integrity, label quality flags, storage mass balance,
geographic grid shapes, panel label fit, plus a headless end-to-end run that
exercises `T`, `G`, `H`, `D`, `F`, `B`, reset and quit.

**31. What still needs a human?**
The visual pass on the venue display: slider drag feel, help overlay legibility,
dashboard readability, the geographic overlay, and mouse ergonomics. Headless tests
prove the code paths run, not that they look good on a projector.

**32. What breaks on a different machine?**
Thread optimum (measured on this i7 only), OpenVINO version compatibility with the
IR, a missing `--host`/display driver, and the fixed 1280 × 800 layout. Network is
needed only for re-acquiring raw data.

**33. What is the actual innovation here?**
Not the CNN. It is the full loop: one frozen preprocessing contract shared by
training and serving, a simulator surrogate fast enough to make interventions
interactive, a budget-aware search whose proposals are verified by the physical
model, and a disclosure discipline that keeps simulated, reanalysis and observed
numbers visibly separate.

**34. What is the biggest weakness?**
Circular supervision. Our labels come from an uncalibrated prototype engine, so
"accuracy" measures imitation of that engine. Until there is observed flood data,
this is a scenario explorer and a teaching tool — and we present it as exactly that.

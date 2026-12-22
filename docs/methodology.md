# FIRELINE TWIN — Technical Methodology

## 1. Retrofit Data-Agnostic Pipeline
`backend/adapter.py` normalizes heterogeneous environmental inputs (CSV, GeoTIFF, JSON) onto a canonical `64 × 64` grid (`100 m` resolution, `1.0 ha/cell`) as a `float32` tensor of shape `(8, 64, 64)`:

1. **Deduplication & Schema Mapping:** Maps `cell_id` (`C0000`–`C4095`) to `(x, y)` coordinates and removes duplicate rows.
2. **SI Unit Normalization:** Converts elevation (`ft → m`), wind speed (`km/h → m/s`), and thermal readings (`pct → [0, 1]`).
3. **Corrupt & Sentinel Filtering:** Drops `-999.0` sentinels, empty strings, and out-of-range wind directions (`> 360°`).
4. **Spatial Imputation:** Fills missing terrain/fuel/moisture cells via Euclidean Distance Transform (nearest-neighbor / IDW).

**Observed Data-Hygiene Audit (`backend/verify_pipeline.py`):**
- Raw terrain rows: `4,186` (`90` duplicate rows removed)
- Raw weather rows: `1,571` (`75` corrupt rows dropped)
- Resources loaded: `6` units (`U1`–`U6`)
- Canonical output tensor: `(8, 64, 64)` `float32`, `0` NaNs, `0` Infs

---

## 2. Hybrid Physics & Predictive Core
`backend/physics.py` models wildfire spread on a 8-connected Moore neighborhood (`10 min/tick`) using an NHESS-inspired Cellular Automata formulation:

$$p_{\text{spread}} = \min\!\left(0.95,\; \frac{p_{\text{base}} \cdot p_{\text{wind}} \cdot p_{\text{slope}}}{d_{\text{diag}}}\right)$$

- **Directional Wind Factor:**
  $$p_{\text{wind}} = \exp\!\left(V \left(c_1 + c_2(\cos\theta - 1)\right)\right), \quad c_1 = 0.045,\; c_2 = 0.131$$
  where $V$ is wind speed ($\text{m/s}$) and $\theta$ is the angle between spread direction and downwind vector.
- **Steep-Slope Regime Switch ($>25^\circ$):**
  $$p_{\text{slope}} = \exp(a_s \cdot \phi), \quad a_s = \begin{cases} 0.095 & \phi > 25^\circ \\ 0.068 & \phi \le 25^\circ \end{cases}$$
- **Wind-Driven Spotting & Validation:** Supports ember spotting jumps under high-wind regimes and is calibrated against `CAL01` ground truth (`calibration_truth.csv`) using AUROC, PR-AUC, and Brier Score across spatial checkpoints.

---

## 3. The Blackout (Partial Observability)
`backend/blackout.py` reconstructs fire state under sensor outages and delayed telemetry:

1. **Strict Causality:** At any `checkpoint`, only packets with `available_step <= checkpoint` are ingested (verified across all `15` checkpoints of `CAL01`, `BLIND01`, and `BLIND02` with `0` causality leaks).
2. **Bayesian Sensor-Reliability Weighting:** Conflicting observations at `(event_step, x, y)` are fused via log-odds updates weighted by source priors (`GROUND_A`, `DRONE_A`, `DRONE_B`, `SAT_A`) and per-packet `quality_hint`.
3. **Stale-Packet Roll-Forward:** Observations with `event_step < checkpoint` are rolled forward to `checkpoint` using `physics.roll_forward_belief` under resolved causal weather.
4. **30-Trial Monte Carlo Forecasting:** Samples `30` stochastic CA trajectories from the reconstructed belief state to output `64 × 64` `p_active`, `p_cumulative`, `p_new_30m` ($+3$ ticks), and `p_new_60m` ($+6$ ticks) matrices alongside `blackout_mask` and `conflict_mask`.

---

## 4. Multi-Agent Optimization & Benchmarks
`backend/agents.py` compares greedy proximity dispatch (`baseline`), risk-weighted Hungarian assignment via `scipy.optimize.linear_sum_assignment` (`optimized`), and proactive downwind firebreak placement (`optimized_firebreaks`) across `30` paired-seed trials with a `+90°` wind shift injected at `T = 12` (`/outputs/monte_carlo_benchmark.json`):

| Strategy | Burned Area (ha) | Containment Time (min) | Resource Consumption | Travel Distance (km) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | `10.60 ± 0.32` | `55.00 ± 1.90` | `5.43 ± 1.14` | `20.87 ± 0.75` |
| `optimized` | `10.30 ± 0.42` | `50.67 ± 1.68` | `5.27 ± 0.94` | `19.79 ± 0.89` |
| `optimized_firebreaks` | `13.03 ± 0.95` | `66.33 ± 5.05` | `41.47 ± 5.30` | `24.17 ± 0.69` |

---

## 5. Assumptions & Limitations
- **CA Approximation of Rothermel:** Uses a discrete 8-neighbor Cellular Automata kernel rather than continuous PDE/Rothermel surface-fire integration.
- **Grid & Time Quantization:** Fixed `100 m` spatial cells (`64 × 64`) and `10 min` discrete ticks; sub-cell flame-front geometry and spot-fire aerodynamics are approximated.
- **Synthetic Benchmark Scope:** `BLIND01`/`BLIND02` sensor blackouts, resource capacities, and wind-shift evaluations are benchmarked on synthetic/simulated telemetry streams rather than live field incidents.

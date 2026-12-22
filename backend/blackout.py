"""Causality-enforced sensor blackout reconstruction and 30-trial Monte Carlo forecaster."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from .adapter import (
    GRID_SIZE,
    SCENARIOS,
    STATE_BURNED,
    STATE_BURNING,
    STATE_NONFLAMMABLE,
    STATE_UNBURNED,
    TerrainData,
    cell_id_to_xy,
    create_initial_grid,
    load_csv,
    load_terrain,
    _safe_float,
)
from .physics import roll_forward_belief, step_fire_ca

MC_TRIALS = 30
TICKS_30M = 3
TICKS_60M = 6

# Bayesian source reliability priors keyed by sensor_sources.csv source_id
_SOURCE_PRIORS: dict[str, float] = {
    "GROUND_A": 0.92,
    "DRONE_A": 0.86,
    "DRONE_B": 0.84,
    "SAT_A": 0.78,
}


def _normalize_thermal(value: float, unit: str) -> float:
    """Normalize thermal_value to [0, 1] fraction."""
    u = unit.strip().lower()
    if u == "pct":
        value = value / 100.0
    return max(0.0, min(1.0, value))


def _bayesian_posterior(observations: list[tuple[float, float, float]]) -> tuple[float, bool]:
    """Combine (norm_thermal, quality_hint, source_prior) via log-odds Bayes rule.

    Returns (posterior_burning_prob, has_conflict).
    """
    if not observations:
        return 0.0, False

    thermals = [obs[0] for obs in observations]
    has_conflict = (max(thermals) - min(thermals)) > 0.35

    log_odds = 0.0
    for norm_thermal, quality_hint, source_prior in observations:
        q = max(0.05, min(0.99, quality_hint))
        eff_rel = min(0.97, max(0.52, source_prior * (0.5 + 0.5 * q)))
        lr = eff_rel / (1.0 - eff_rel)
        # Continuous evidence polarity centered at 0.5 thermal threshold
        polarity = (norm_thermal - 0.45) * 2.0
        log_odds += polarity * math.log(lr)

    prob = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, log_odds))))
    return prob, has_conflict


def _resolve_weather_timeline(
    weather_rows: list[dict[str, str]],
    scenario: str,
    checkpoint: int,
    horizon_steps: int = TICKS_60M,
) -> tuple[dict[int, tuple[float, float]], tuple[float, float], int]:
    """Filter weather packets strictly by available_step <= checkpoint and sanitize units."""
    sc_meta = SCENARIOS[scenario]
    default_weather = (float(sc_meta["default_wind_dir"]), float(sc_meta["default_wind_speed"]))

    valid_packets = [
        r for r in weather_rows
        if r["scenario_id"] == scenario and int(r["available_step"]) <= checkpoint
    ]

    by_event_step: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for pkt in valid_packets:
        w_dir = _safe_float(pkt["wind_from_deg"])
        w_spd = _safe_float(pkt["wind_speed"])
        if w_dir is None or w_spd is None:
            continue
        if not (0.0 <= w_dir <= 360.0):
            continue  # Drop corrupt out-of-range wind direction (e.g. 400.0)
        if w_spd < 0.0 or w_spd > 60.0:
            continue
        if pkt["speed_unit"].strip().lower() == "km/h":
            w_spd = w_spd / 3.6
        by_event_step[int(pkt["event_step"])].append((w_dir, w_spd))

    resolved_by_event: dict[int, tuple[float, float]] = {}
    for ev_step, readings in by_event_step.items():
        dirs_x = [math.cos(math.radians(d)) for d, _ in readings]
        dirs_y = [math.sin(math.radians(d)) for d, _ in readings]
        mean_dir = (math.degrees(math.atan2(sum(dirs_y), sum(dirs_x))) + 360.0) % 360.0
        mean_spd = sum(s for _, s in readings) / len(readings)
        resolved_by_event[ev_step] = (mean_dir, mean_spd)

    weather_by_step: dict[int, tuple[float, float]] = {}
    cur = default_weather
    for step in range(0, checkpoint + horizon_steps + 1):
        if step in resolved_by_event:
            cur = resolved_by_event[step]
        weather_by_step[step] = cur

    return weather_by_step, cur, len(valid_packets)


def reconstruct_and_forecast(
    scenario: str,
    checkpoint: int,
    seed: int = 202601,
    terrain: TerrainData | None = None,
    n_trials: int = MC_TRIALS,
) -> dict[str, Any]:
    """Reconstruct belief state at `checkpoint` under strict causality and run 30 MC trials."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if checkpoint < 0:
        raise ValueError("checkpoint must be non-negative")

    if terrain is None:
        terrain = load_terrain()

    thermal_rows = load_csv("thermal_packets.csv")
    weather_rows = load_csv("weather_packets.csv")
    source_rows = load_csv("sensor_sources.csv")
    checkpoint_rows = load_csv("checkpoints.csv")
    truth_rows = load_csv("calibration_truth.csv")

    known_sources = {r["source_id"] for r in source_rows}
    cp_meta = next(
        (r for r in checkpoint_rows if r["scenario_id"] == scenario and int(r["cutoff_step"]) == checkpoint),
        None,
    )
    h1 = int(cp_meta["forecast_horizon_steps_1"]) if cp_meta else TICKS_30M
    h2 = int(cp_meta["forecast_horizon_steps_2"]) if cp_meta else TICKS_60M

    # 1. Strict causality: available_step <= checkpoint
    valid_thermal = [
        r for r in thermal_rows
        if r["scenario_id"] == scenario and int(r["available_step"]) <= checkpoint
    ]
    max_avail_thermal = max((int(r["available_step"]) for r in valid_thermal), default=0)

    weather_by_step, current_weather, weather_pkt_count = _resolve_weather_timeline(
        weather_rows, scenario, checkpoint, horizon_steps=h2
    )

    # 2. Group thermal packets by (event_step, x, y) for Bayesian conflict resolution
    obs_by_step_cell: dict[int, dict[tuple[int, int], list[tuple[float, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    recently_observed = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)

    for r in valid_thermal:
        sid = r["source_id"]
        if sid not in known_sources:
            continue
        ev_step = int(r["event_step"])
        x, y = cell_id_to_xy(r["cell_id"])
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            continue
        t_raw = _safe_float(r["thermal_value"])
        q_hint = _safe_float(r["quality_hint"])
        if t_raw is None or q_hint is None:
            continue
        norm_val = _normalize_thermal(t_raw, r["thermal_unit"])
        prior = _SOURCE_PRIORS.get(sid, 0.75)
        obs_by_step_cell[ev_step][(x, y)].append((norm_val, q_hint, prior))
        if ev_step >= max(0, checkpoint - 3):
            recently_observed[y, x] = 1

    # 3. Resolve conflicts and roll stale event_step packets forward via physics.py
    conflict_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    blackout_mask = (recently_observed == 0).astype(np.uint8)

    reconstructed_active_prob = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    base_cells, _ = create_initial_grid(terrain, scenario)
    reconstructed_active_prob[base_cells == STATE_BURNING] = 0.6

    stale_packets_rolled = 0
    for ev_step, cell_map in sorted(obs_by_step_cell.items()):
        step_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        step_grid[terrain.non_flammable == 1] = STATE_NONFLAMMABLE
        step_probs = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

        for (x, y), obs_list in cell_map.items():
            prob, has_conflict = _bayesian_posterior(obs_list)
            if has_conflict:
                conflict_mask[y, x] = 1
            step_probs[y, x] = prob
            if prob >= 0.55:
                step_grid[y, x] = STATE_BURNING

        if ev_step < checkpoint and np.any(step_grid == STATE_BURNING):
            # Roll forward only from recent or high-confidence stale snapshots to keep runtime fast
            if checkpoint - ev_step <= 18:
                stale_packets_rolled += len(cell_map)
                rolled = roll_forward_belief(
                    step_grid,
                    event_step=ev_step,
                    target_step=checkpoint,
                    terrain=terrain,
                    weather_by_step=weather_by_step,
                    default_weather=current_weather,
                    rng=np.random.default_rng(seed + ev_step * 31 + checkpoint),
                )
                reconstructed_active_prob = np.maximum(
                    reconstructed_active_prob,
                    np.where(rolled == STATE_BURNING, 0.70, 0.0).astype(np.float32),
                )
        else:
            reconstructed_active_prob = np.maximum(reconstructed_active_prob, step_probs)

    reconstructed_active_prob[terrain.non_flammable == 1] = 0.0

    # 4. Run 30 Monte Carlo CA trials from reconstructed belief state
    active_hits = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    cum_hits = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    new_30m_hits = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    new_60m_hits = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    for trial in range(n_trials):
        rng = np.random.default_rng(seed + checkpoint * 1009 + trial * 97)
        trial_cells = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        trial_cells[terrain.non_flammable == 1] = STATE_NONFLAMMABLE

        draw = rng.random((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        burning_now = (draw < reconstructed_active_prob) & (trial_cells == STATE_UNBURNED)
        trial_cells[burning_now] = STATE_BURNING
        trial_age = np.where(burning_now, 1, 0).astype(np.uint8)

        active_hits += (trial_cells == STATE_BURNING).astype(np.float32)
        cum_hits += ((trial_cells == STATE_BURNING) | (trial_cells == STATE_BURNED)).astype(np.float32)

        c30, a30 = trial_cells.copy(), trial_age.copy()
        for dt in range(1, h1 + 1):
            w_dir, w_spd = weather_by_step.get(checkpoint + dt, current_weather)
            c30, a30 = step_fire_ca(c30, a30, terrain, w_dir, w_spd, rng=rng)

        newly_30 = ((c30 == STATE_BURNING) | (c30 == STATE_BURNED)) & (trial_cells == STATE_UNBURNED)
        new_30m_hits += newly_30.astype(np.float32)

        c60, a60 = c30, a30
        for dt in range(h1 + 1, h2 + 1):
            w_dir, w_spd = weather_by_step.get(checkpoint + dt, current_weather)
            c60, a60 = step_fire_ca(c60, a60, terrain, w_dir, w_spd, rng=rng)

        newly_60 = ((c60 == STATE_BURNING) | (c60 == STATE_BURNED)) & (trial_cells == STATE_UNBURNED)
        new_60m_hits += newly_60.astype(np.float32)

    p_active = active_hits / float(n_trials)
    p_cumulative = cum_hits / float(n_trials)
    p_new_30m = new_30m_hits / float(n_trials)
    p_new_60m = new_60m_hits / float(n_trials)

    # 5. Calibration truth evaluation if available for this scenario/checkpoint
    truth_pts = [
        r for r in truth_rows
        if r["scenario_id"] == scenario and int(r["cutoff_step"]) == checkpoint and int(r["burning_now"]) == 1
    ]
    truth_hits = 0
    for tr in truth_pts:
        tx, ty = cell_id_to_xy(tr["cell_id"])
        if 0 <= tx < GRID_SIZE and 0 <= ty < GRID_SIZE:
            if p_active[ty, tx] >= 0.25 or p_cumulative[ty, tx] >= 0.25:
                truth_hits += 1

    return {
        "scenario": scenario,
        "checkpoint": checkpoint,
        "sim_minutes": int(cp_meta["cutoff_minute"]) if cp_meta else checkpoint * 10,
        "mc_trials": n_trials,
        "causality_filter": f"available_step <= {checkpoint}",
        "max_available_step_ingested": max_avail_thermal,
        "thermal_packets_ingested": len(valid_thermal),
        "weather_packets_ingested": weather_pkt_count,
        "stale_packets_rolled": stale_packets_rolled,
        "resolved_weather": {
            "wind_from_deg": round(current_weather[0], 2),
            "wind_speed_ms": round(current_weather[1], 2),
        },
        "calibration_truth_burning": len(truth_pts),
        "calibration_truth_hits": truth_hits,
        "p_active": np.round(p_active, 4).tolist(),
        "p_cumulative": np.round(p_cumulative, 4).tolist(),
        "p_new_30m": np.round(p_new_30m, 4).tolist(),
        "p_new_60m": np.round(p_new_60m, 4).tolist(),
        "blackout_mask": blackout_mask.astype(int).tolist(),
        "conflict_mask": conflict_mask.astype(int).tolist(),
    }

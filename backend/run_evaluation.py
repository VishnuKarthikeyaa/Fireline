"""Quantitative evaluation & deliverable generator for FIRELINE TWIN."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapter import (  # noqa: E402
    GRID_SIZE,
    SCENARIOS,
    STATE_BURNING,
    cell_id_to_xy,
    create_initial_grid,
    load_csv,
    load_terrain,
)
from backend.agents import (  # noqa: E402
    BaselineDispatcher,
    OptimizedDispatcher,
    SimulationState,
    _apply_unit_action,
    _handle_cooldown,
    load_fleet_from_csv,
)
from backend.blackout import reconstruct_and_forecast  # noqa: E402
from backend.physics import compute_risk_fields, step_fire_ca, wind_from_to_vector  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
N_TRIALS = 30
EVAL_TICKS = 36
WIND_SHIFT_TICK = 12


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact AUROC using rank statistics."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Average ranks for ties
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute step-wise Average Precision (PR-AUC)."""
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / (tp + fp)
    return float(precision[y_sorted == 1].sum() / n_pos)


def _brier(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Brier score (mean squared error of probabilities)."""
    return float(np.mean((y_score - y_true) ** 2))


def evaluate_cal01_and_export_blind() -> None:
    """1. Evaluate blackout.py on CAL01 and export BLIND01/BLIND02 predictions."""
    print("=== 1. CAL01 VALIDATION & BLIND FORECASTS ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    terrain = load_terrain()
    truth_rows = load_csv("calibration_truth.csv")
    checkpoints = load_csv("checkpoints.csv")

    truth_by_cp: dict[int, dict[tuple[int, int], tuple[int, int, int, int]]] = defaultdict(dict)
    for r in truth_rows:
        if r["scenario_id"] == "CAL01":
            cp = int(r["cutoff_step"])
            x, y = cell_id_to_xy(r["cell_id"])
            truth_by_cp[cp][(x, y)] = (
                int(r["burning_now"]),
                int(r["affected_now"]),
                int(r["new_affected_3"]),
                int(r["new_affected_6"]),
            )

    cal_cps = sorted(truth_by_cp.keys())
    y_true_cols: dict[str, list[int]] = {k: [] for k in ("p_active", "p_cumulative", "p_new_30m", "p_new_60m")}
    y_pred_cols: dict[str, list[float]] = {k: [] for k in ("p_active", "p_cumulative", "p_new_30m", "p_new_60m")}

    for cp in cal_cps:
        res = reconstruct_and_forecast("CAL01", cp, terrain=terrain)
        for (x, y), (b_now, a_now, n3, n6) in truth_by_cp[cp].items():
            y_true_cols["p_active"].append(b_now)
            y_true_cols["p_cumulative"].append(a_now)
            y_true_cols["p_new_30m"].append(n3)
            y_true_cols["p_new_60m"].append(n6)

            y_pred_cols["p_active"].append(float(res["p_active"][y][x]))
            y_pred_cols["p_cumulative"].append(float(res["p_cumulative"][y][x]))
            y_pred_cols["p_new_30m"].append(float(res["p_new_30m"][y][x]))
            y_pred_cols["p_new_60m"].append(float(res["p_new_60m"][y][x]))

    print(f"{'Metric':<15} {'AUROC':>10} {'PR-AUC':>10} {'Brier':>10}")
    print("-" * 48)
    for key in ("p_active", "p_cumulative", "p_new_30m", "p_new_60m"):
        yt = np.asarray(y_true_cols[key], dtype=np.int32)
        yp = np.asarray(y_pred_cols[key], dtype=np.float64)
        print(f"{key:<15} {_auroc(yt, yp):>10.4f} {_pr_auc(yt, yp):>10.4f} {_brier(yt, yp):>10.4f}")

    # Export BLIND01 & BLIND02 per-cell predictions
    blind_csv_path = OUTPUT_DIR / "blind_predictions.csv"
    blind_cps = [
        (r["scenario_id"], int(r["cutoff_step"]))
        for r in checkpoints
        if r["scenario_id"] in ("BLIND01", "BLIND02")
    ]
    with blind_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "checkpoint", "x", "y", "p_active", "p_cumulative", "p_new_30m", "p_new_60m"])
        for sc, cp in blind_cps:
            res = reconstruct_and_forecast(sc, cp, terrain=terrain)
            pa, pc = res["p_active"], res["p_cumulative"]
            p30, p60 = res["p_new_30m"], res["p_new_60m"]
            for y in range(GRID_SIZE):
                for x in range(GRID_SIZE):
                    writer.writerow([sc, cp, x, y, pa[y][x], pc[y][x], p30[y][x], p60[y][x]])

    print(f"\n[SAVED] {blind_csv_path} ({len(blind_cps) * GRID_SIZE * GRID_SIZE} rows)\n")


class _HungarianNoFirebreakDispatcher:
    """Risk-weighted Hungarian dispatcher (active fire suppression only, no proactive firebreaks)."""

    def dispatch(
        self,
        state: SimulationState,
        terrain: Any,
        wind_dir_deg: float,
        wind_speed_ms: float,
    ) -> None:
        wx, wy = wind_from_to_vector(wind_dir_deg)
        p_new_30m = state.risk30
        burning_ys, burning_xs = np.where(state.cells == STATE_BURNING)

        candidates: list[tuple[int, int, float]] = []
        for by, bx in zip(burning_ys.tolist(), burning_xs.tolist()):
            ahead_x = max(0, min(GRID_SIZE - 1, int(round(bx + wx * 2))))
            ahead_y = max(0, min(GRID_SIZE - 1, int(round(by + wy * 2))))
            score = float(terrain.fuel[ahead_y, ahead_x]) * 2.0 + float(p_new_30m[ahead_y, ahead_x]) * 2.2
            candidates.append((bx, by, score))
        candidates.sort(key=lambda item: item[2], reverse=True)
        candidates = candidates[:24]

        available_agents = [ag for ag in state.agents if not _handle_cooldown(ag)]
        if not available_agents or not candidates:
            for ag in available_agents:
                ag.status = "IDLE"
                ag.target = None
                ag.path = []
            return

        cost_matrix = np.full((len(available_agents), len(candidates)), 1e6, dtype=np.float64)
        for i, ag in enumerate(available_agents):
            for j, (tx, ty, val) in enumerate(candidates):
                dist = math.hypot(tx - ag.x, ty - ag.y)
                travel_penalty = dist / max(1.0, float(ag.speed)) * 0.18
                cost_matrix[i, j] = -(val - travel_penalty)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r_idx, c_idx in zip(row_ind.tolist(), col_ind.tolist()):
            ag = available_agents[r_idx]
            tx, ty, _ = candidates[c_idx]
            _apply_unit_action(ag, tx, ty, "SUPPRESS", state.cells, state.burn_age)


def _mean_ci95(values: list[float]) -> tuple[float, float]:
    """Compute mean and 95% confidence interval half-width."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    half = float(student_t.ppf(0.975, df=len(arr) - 1) * se)
    return mean, half


def run_monte_carlo_benchmark() -> None:
    """2. Run 30 paired-seed trials comparing baseline, optimized, and optimized_firebreaks."""
    print("=== 2. MONTE CARLO STRATEGY BENCHMARK (30 PAIRED TRIALS, +90° WIND SHIFT @ T=12) ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    terrain = load_terrain()
    sc = SCENARIOS["BLIND02"]
    init_cells, init_age = create_initial_grid(terrain, "BLIND02")

    # Seed a small 3x3 ignition cluster around C2015 so strategies differentiate clearly
    ix, iy = sc["ignitions"][0]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and terrain.non_flammable[ny, nx] == 0:
                init_cells[ny, nx] = STATE_BURNING
                init_age[ny, nx] = 1

    dispatchers = {
        "baseline": BaselineDispatcher(),
        "optimized": _HungarianNoFirebreakDispatcher(),
        "optimized_firebreaks": OptimizedDispatcher(),
    }

    metrics: dict[str, dict[str, list[float]]] = {
        name: {"burned_ha": [], "containment_min": [], "resource_used": [], "travel_km": []}
        for name in dispatchers
    }

    for trial in range(N_TRIALS):
        seed = 202601 + trial
        w_dir = float(sc["default_wind_dir"])
        w_spd = float(sc["default_wind_speed"])
        r30, r60 = compute_risk_fields(init_cells, terrain, w_dir, w_spd)

        states = {
            name: SimulationState(
                cells=init_cells.copy(),
                burn_age=init_age.copy(),
                risk30=r30.copy(),
                risk60=r60.copy(),
                agents=load_fleet_from_csv(),
            )
            for name in dispatchers
        }

        for tick in range(1, EVAL_TICKS + 1):
            if tick == WIND_SHIFT_TICK:
                w_dir = (w_dir + 90.0) % 360.0

            shared_rng = np.random.default_rng(seed + tick * 7919)
            rng_values = shared_rng.random((GRID_SIZE, GRID_SIZE), dtype=np.float32)

            for name, disp in dispatchers.items():
                st = states[name]
                st.risk30, st.risk60 = compute_risk_fields(st.cells, terrain, w_dir, w_spd)
                disp.dispatch(st, terrain, w_dir, w_spd)
                st.cells, st.burn_age = step_fire_ca(
                    st.cells, st.burn_age, terrain, w_dir, w_spd, rng_values=rng_values
                )
                st.tick = tick
                if st.active_cells == 0 and st.containment_tick is None:
                    st.containment_tick = tick

        for name, st in states.items():
            c_min = (st.containment_tick if st.containment_tick is not None else EVAL_TICKS) * 10.0
            metrics[name]["burned_ha"].append(float(st.burned_cells))
            metrics[name]["containment_min"].append(float(c_min))
            metrics[name]["resource_used"].append(float(st.total_resource_used))
            metrics[name]["travel_km"].append(float(st.total_distance_km))

    summary_rows: list[dict[str, Any]] = []
    for name in ("baseline", "optimized", "optimized_firebreaks"):
        b_m, b_ci = _mean_ci95(metrics[name]["burned_ha"])
        c_m, c_ci = _mean_ci95(metrics[name]["containment_min"])
        r_m, r_ci = _mean_ci95(metrics[name]["resource_used"])
        d_m, d_ci = _mean_ci95(metrics[name]["travel_km"])
        summary_rows.append({
            "strategy": name,
            "trials": N_TRIALS,
            "burned_area_ha_mean": round(b_m, 2),
            "burned_area_ha_ci95": round(b_ci, 2),
            "containment_min_mean": round(c_m, 2),
            "containment_min_ci95": round(c_ci, 2),
            "resource_used_mean": round(r_m, 2),
            "resource_used_ci95": round(r_ci, 2),
            "travel_distance_km_mean": round(d_m, 2),
            "travel_distance_km_ci95": round(d_ci, 2),
        })

    json_path = OUTPUT_DIR / "monte_carlo_benchmark.json"
    csv_path = OUTPUT_DIR / "monte_carlo_benchmark.csv"
    json_path.write_text(
        json.dumps({"trials": N_TRIALS, "wind_shift_tick": WIND_SHIFT_TICK, "results": summary_rows}, indent=2),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"{'Strategy':<22} {'Burned (ha)':>16} {'Contain (min)':>16} {'Resource':>14} {'Travel (km)':>16}")
    print("-" * 88)
    for row in summary_rows:
        print(
            f"{row['strategy']:<22} "
            f"{row['burned_area_ha_mean']:>7.2f} ± {row['burned_area_ha_ci95']:<6.2f} "
            f"{row['containment_min_mean']:>7.2f} ± {row['containment_min_ci95']:<6.2f} "
            f"{row['resource_used_mean']:>6.2f} ± {row['resource_used_ci95']:<5.2f} "
            f"{row['travel_distance_km_mean']:>7.2f} ± {row['travel_distance_km_ci95']:<6.2f}"
        )
    print(f"\n[SAVED] {json_path}")
    print(f"[SAVED] {csv_path}")


if __name__ == "__main__":
    evaluate_cal01_and_export_blind()
    run_monte_carlo_benchmark()

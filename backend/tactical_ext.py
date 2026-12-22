"""Tactical extensions: WUI evacuation risk, manual firebreak injection, and 120-tick history buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .adapter import (
    CELL_METERS,
    GRID_SIZE,
    STATE_BURNING,
    STATE_FIREBREAK,
    STATE_UNBURNED,
    TerrainData,
    create_initial_grid,
)
from .agents import BaselineDispatcher, SimulationState, load_fleet_from_csv
from .physics import compute_risk_fields, step_fire_ca

MAX_MANUAL_FIREBREAKS = 25
MAX_HISTORY_TICKS = 120


@dataclass(frozen=True)
class WuiZone:
    """Geo-registered Nilgiri Wildland-Urban Interface zone."""

    zone_id: str
    name: str
    x: int
    y: int
    population: int
    evac_exits: tuple[tuple[int, int], ...]


WUI_ZONES: tuple[WuiZone, ...] = (
    WuiZone("WUI-OOTY", "Ooty Town Fringe", 12, 48, 4200, ((2, 58), (0, 44))),
    WuiZone("WUI-DODDA", "Doddabetta Road", 46, 18, 1350, ((60, 10), (58, 30))),
    WuiZone("WUI-TRIBAL", "Tribal Settlement East", 52, 44, 680, ((62, 54), (60, 38))),
    WuiZone("WUI-WATER", "Waterworks Station", 22, 16, 420, ((8, 4), (4, 20))),
)


def compute_wui_risk(
    fire_grid: np.ndarray,
    wind_u: float,
    wind_v: float,
    tick: int,
) -> dict[str, Any]:
    """Compute vectorized Time-To-Impact (TTI min) and evacuation vectors for all 4 WUI zones."""
    burning_yx = np.argwhere(fire_grid == STATE_BURNING)
    wind_speed = float(np.hypot(wind_u, wind_v))
    if wind_speed > 1e-6:
        wu_norm = wind_u / wind_speed
        wv_norm = wind_v / wind_speed
    else:
        wu_norm, wv_norm = 0.0, 0.0

    zones_out: list[dict[str, Any]] = []
    highest_alert = "SAFE"

    for zone in WUI_ZONES:
        if len(burning_yx) == 0:
            best_exit = zone.evac_exits[0]
            zones_out.append({
                "zone_id": zone.zone_id,
                "name": zone.name,
                "x": zone.x,
                "y": zone.y,
                "population": zone.population,
                "nearest_fire_m": None,
                "tti_min": None,
                "status": "SAFE",
                "evac_target": [best_exit[0], best_exit[1]],
                "evac_vector": [best_exit[0] - zone.x, best_exit[1] - zone.y],
            })
            continue

        by = burning_yx[:, 0].astype(np.float64)
        bx = burning_yx[:, 1].astype(np.float64)
        dx = zone.x - bx
        dy = zone.y - by
        dists_cells = np.hypot(dx, dy)
        nearest_idx = int(np.argmin(dists_cells))
        min_dist_m = float(dists_cells[nearest_idx] * CELL_METERS)

        if min_dist_m <= 1e-6:
            tti_min = 0.0
        else:
            ux = float(dx[nearest_idx] / dists_cells[nearest_idx])
            uy = float(dy[nearest_idx] / dists_cells[nearest_idx])
            downwind_align = max(0.0, ux * wu_norm + uy * wv_norm)
            # Base spread ~12 m/min + wind-assisted acceleration along fire->zone vector
            eff_speed_m_per_min = 12.0 + downwind_align * wind_speed * 2.5
            tti_min = round(min_dist_m / eff_speed_m_per_min, 1)

        if tti_min <= 30.0:
            status = "EVACUATE"
            highest_alert = "EVACUATE"
        elif tti_min <= 60.0:
            status = "PREPARE"
            if highest_alert != "EVACUATE":
                highest_alert = "PREPARE"
        else:
            status = "SAFE"

        # Pick shortest safe evacuation exit maximizing clearance from active fire
        exits_arr = np.asarray(zone.evac_exits, dtype=np.float64)
        exit_dists_from_zone = np.hypot(exits_arr[:, 0] - zone.x, exits_arr[:, 1] - zone.y)
        fire_to_exits = np.hypot(
            exits_arr[:, 0:1] - bx[None, :],
            exits_arr[:, 1:2] - by[None, :],
        )
        min_fire_clearance = np.min(fire_to_exits, axis=1)
        # Score favors short travel and high clearance from active fire
        evac_scores = min_fire_clearance - 0.5 * exit_dists_from_zone
        best_exit_idx = int(np.argmax(evac_scores))
        best_exit = zone.evac_exits[best_exit_idx]

        zones_out.append({
            "zone_id": zone.zone_id,
            "name": zone.name,
            "x": zone.x,
            "y": zone.y,
            "population": zone.population,
            "nearest_fire_m": round(min_dist_m, 1),
            "tti_min": tti_min,
            "status": status,
            "evac_target": [best_exit[0], best_exit[1]],
            "evac_vector": [best_exit[0] - zone.x, best_exit[1] - zone.y],
        })

    return {
        "tick": tick,
        "highest_alert": highest_alert,
        "zones": zones_out,
    }


class TacticalExtensionState:
    """Holds the 3rd 'manual' simulation slot and 120-tick history ring buffer."""

    def __init__(self) -> None:
        self.manual_sim: SimulationState | None = None
        self.manual_firebreaks_placed: int = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=MAX_HISTORY_TICKS)

    def init_session(
        self,
        terrain: TerrainData,
        scenario: str,
        wind_dir_deg: float,
        wind_speed_ms: float,
        baseline: SimulationState,
        optimized: SimulationState,
        wind_u: float,
        wind_v: float,
    ) -> None:
        """Initialize the manual simulation slot and record tick 0 snapshot."""
        m_cells, m_age = create_initial_grid(terrain, scenario)
        r30, r60 = compute_risk_fields(m_cells, terrain, wind_dir_deg, wind_speed_ms)
        self.manual_sim = SimulationState(
            cells=m_cells,
            burn_age=m_age,
            risk30=r30,
            risk60=r60,
            agents=load_fleet_from_csv(),
        )
        self.manual_firebreaks_placed = 0
        self.history.clear()
        self.record_snapshot(0, baseline, optimized, wind_u, wind_v)

    def step_manual(
        self,
        terrain: TerrainData,
        wind_dir_deg: float,
        wind_speed_ms: float,
        seed: int,
        next_tick: int,
    ) -> None:
        """Advance the manual simulation slot using identical shared RNG draws."""
        if self.manual_sim is None:
            return
        shared_rng = np.random.default_rng(seed + next_tick * 7919)
        rng_values = shared_rng.random((GRID_SIZE, GRID_SIZE), dtype=np.float32)

        self.manual_sim.risk30, self.manual_sim.risk60 = compute_risk_fields(
            self.manual_sim.cells, terrain, wind_dir_deg, wind_speed_ms
        )
        BaselineDispatcher().dispatch(self.manual_sim, terrain, wind_dir_deg, wind_speed_ms)
        self.manual_sim.cells, self.manual_sim.burn_age = step_fire_ca(
            self.manual_sim.cells,
            self.manual_sim.burn_age,
            terrain,
            wind_dir_deg,
            wind_speed_ms,
            rng_values=rng_values,
        )
        self.manual_sim.risk30, self.manual_sim.risk60 = compute_risk_fields(
            self.manual_sim.cells, terrain, wind_dir_deg, wind_speed_ms
        )
        self.manual_sim.tick = next_tick
        if self.manual_sim.active_cells == 0 and self.manual_sim.containment_tick is None:
            self.manual_sim.containment_tick = next_tick

    def inject_firebreaks(
        self,
        cells_coords: list[list[int]],
        target_sim: Literal["manual", "optimized"],
        optimized_sim: SimulationState,
    ) -> dict[str, Any]:
        """Apply up to MAX_MANUAL_FIREBREAKS (25) firebreaks onto valid unburned cells."""
        if len(cells_coords) > MAX_MANUAL_FIREBREAKS:
            raise ValueError(f"Budget cap exceeded: max {MAX_MANUAL_FIREBREAKS} cells per operation.")

        target = self.manual_sim if target_sim == "manual" else optimized_sim
        if target is None:
            raise RuntimeError("Target simulation not initialized.")

        applied: list[list[int]] = []
        skipped: list[list[int]] = []
        for pt in cells_coords:
            if len(pt) < 2:
                continue
            x, y = int(pt[0]), int(pt[1])
            if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
                skipped.append([x, y])
                continue
            if target.cells[y, x] == STATE_UNBURNED:
                target.cells[y, x] = STATE_FIREBREAK
                target.burn_age[y, x] = 0
                applied.append([x, y])
            else:
                skipped.append([x, y])

        if target_sim == "manual":
            self.manual_firebreaks_placed += len(applied)

        return {
            "target_sim": target_sim,
            "applied_count": len(applied),
            "skipped_count": len(skipped),
            "applied_cells": applied,
            "budget_cap": MAX_MANUAL_FIREBREAKS,
            "manual_burned_ha": self.manual_sim.burned_cells if self.manual_sim else None,
            "optimized_burned_ha": optimized_sim.burned_cells,
        }

    def record_snapshot(
        self,
        tick: int,
        baseline: SimulationState,
        optimized: SimulationState,
        wind_u: float,
        wind_v: float,
    ) -> None:
        """Store compact tick snapshot in the 120-tick ring buffer."""
        wui_status = compute_wui_risk(optimized.cells, wind_u, wind_v, tick)
        snapshot = {
            "tick": tick,
            "fire_grid": optimized.cells.astype(int).tolist(),
            "baseline_grid": baseline.cells.astype(int).tolist(),
            "manual_grid": self.manual_sim.cells.astype(int).tolist() if self.manual_sim else None,
            "agents": [a.to_dict() for a in optimized.agents],
            "wui_status": wui_status,
            "metrics": {
                "baseline_burned_ha": baseline.burned_cells,
                "optimized_burned_ha": optimized.burned_cells,
                "manual_burned_ha": self.manual_sim.burned_cells if self.manual_sim else None,
                "optimized_contained_cells": optimized.contained_cells,
                "baseline_active_cells": baseline.active_cells,
                "optimized_active_cells": optimized.active_cells,
            },
        }
        self.history.append(snapshot)

    def get_snapshot(self, tick: int) -> dict[str, Any] | None:
        """Retrieve a past tick snapshot instantaneously from the ring buffer."""
        for snap in self.history:
            if snap["tick"] == tick:
                return snap
        return None

    def get_range(self) -> dict[str, Any]:
        """Return available tick bounds currently stored in the ring buffer."""
        if not self.history:
            return {"count": 0, "min_tick": None, "max_tick": None, "max_capacity": MAX_HISTORY_TICKS}
        return {
            "count": len(self.history),
            "min_tick": self.history[0]["tick"],
            "max_tick": self.history[-1]["tick"],
            "max_capacity": MAX_HISTORY_TICKS,
        }

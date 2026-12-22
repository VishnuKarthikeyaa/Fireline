"""Multi-agent firefighting dispatchers: Baseline (greedy) vs Optimized (LAP + firebreaks)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .adapter import (
    CELL_METERS,
    GRID_SIZE,
    STATE_BURNED,
    STATE_BURNING,
    STATE_FIREBREAK,
    STATE_UNBURNED,
    TerrainData,
    cell_id_to_xy,
    load_csv,
)
from .physics import compute_risk_fields, step_fire_ca, wind_from_to_vector


@dataclass
class AgentUnit:
    """Represents a firefighting unit loaded from core_reference/resources.csv."""

    unit_id: str
    unit_type: str
    label: str
    x: int
    y: int
    speed: float
    capacity: int
    max_capacity: int
    suppression_radius: int
    cooldown_ticks: int
    cooldown: int = 0
    status: str = "IDLE"
    target: tuple[int, int] | None = None
    path: list[list[int]] = field(default_factory=list)
    distance_km: float = 0.0
    resource_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize unit state for API responses."""
        return {
            "id": self.unit_id,
            "type": self.unit_type,
            "label": self.label,
            "x": self.x,
            "y": self.y,
            "target": list(self.target) if self.target else None,
            "path": self.path,
            "speed": self.speed,
            "capacity": self.capacity,
            "maxCapacity": self.max_capacity,
            "suppressionRadius": self.suppression_radius,
            "cooldown": self.cooldown,
            "status": self.status,
            "distanceKm": round(self.distance_km, 3),
            "resourceUsed": self.resource_used,
        }


def load_fleet_from_csv() -> list[AgentUnit]:
    """Instantiate firefighting units from core_reference/resources.csv."""
    rows = load_csv("core_reference/resources.csv")
    fleet: list[AgentUnit] = []
    for r in rows:
        x, y = cell_id_to_xy(r["start_cell"])
        speed_m_per_min = float(r["speed_m_per_min"])
        # Convert m/min to grid cells per 10-minute tick (100m/cell)
        speed_cells = max(1.0, (speed_m_per_min * 10.0) / CELL_METERS)
        cap = int(r["capacity_cells"])
        cooldown_ticks = max(1, round(float(r["cooldown_min"]) / 10.0))
        uid = r["unit_id"].strip()
        utype = "aerial" if speed_m_per_min >= 90 else ("tanker" if speed_m_per_min >= 75 else "crew")
        fleet.append(
            AgentUnit(
                unit_id=uid,
                unit_type=utype,
                label=f"Unit {uid}",
                x=x,
                y=y,
                speed=round(speed_cells, 2),
                capacity=cap,
                max_capacity=cap,
                suppression_radius=1,
                cooldown_ticks=cooldown_ticks,
            )
        )
    return fleet


@dataclass
class SimulationState:
    """Mutable state of a single simulation branch (Baseline or Optimized)."""

    cells: np.ndarray
    burn_age: np.ndarray
    risk30: np.ndarray
    risk60: np.ndarray
    agents: list[AgentUnit]
    tick: int = 0
    containment_tick: int | None = None

    @property
    def burned_cells(self) -> int:
        return int(np.sum((self.cells == STATE_BURNING) | (self.cells == STATE_BURNED)))

    @property
    def active_cells(self) -> int:
        return int(np.sum(self.cells == STATE_BURNING))

    @property
    def contained_cells(self) -> int:
        return int(np.sum(self.cells == STATE_FIREBREAK))

    @property
    def total_distance_km(self) -> float:
        return float(sum(a.distance_km for a in self.agents))

    @property
    def total_resource_used(self) -> int:
        return int(sum(a.resource_used for a in self.agents))

    def to_dict(self) -> dict[str, Any]:
        """Serialize grid and fleet telemetry."""
        return {
            "tick": self.tick,
            "burned_area_ha": self.burned_cells,
            "active_fire_cells": self.active_cells,
            "contained_cells": self.contained_cells,
            "containment_tick": self.containment_tick,
            "total_distance_km": round(self.total_distance_km, 2),
            "total_resource_used": self.total_resource_used,
            "cells": self.cells.astype(int).tolist(),
            "risk30": np.round(self.risk30, 3).tolist(),
            "risk60": np.round(self.risk60, 3).tolist(),
            "agents": [a.to_dict() for a in self.agents],
        }


def _apply_unit_action(
    ag: AgentUnit,
    target_x: int,
    target_y: int,
    mode: str,
    cells: np.ndarray,
    burn_age: np.ndarray,
) -> None:
    """Move unit toward target and apply suppression or firebreak within radius."""
    ag.target = (target_x, target_y)
    dx = target_x - ag.x
    dy = target_y - ag.y
    dist = math.hypot(dx, dy)

    if dist > 0.5:
        step = min(dist, float(ag.speed))
        nx = max(0, min(GRID_SIZE - 1, int(round(ag.x + (dx / dist) * step))))
        ny = max(0, min(GRID_SIZE - 1, int(round(ag.y + (dy / dist) * step))))
        moved = math.hypot(nx - ag.x, ny - ag.y)
        ag.distance_km += (moved * CELL_METERS) / 1000.0
        ag.x, ag.y = nx, ny
        ag.path = [[ag.x, ag.y], [target_x, target_y]]
        ag.status = "EN ROUTE"

    if math.hypot(target_x - ag.x, target_y - ag.y) <= 1.6 and ag.capacity > 0:
        ag.status = "FIREBREAK" if mode == "FIREBREAK" else "SUPPRESSING"
        r = ag.suppression_radius
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                if ag.capacity <= 0:
                    break
                tx, ty = ag.x + ox, ag.y + oy
                if not (0 <= tx < GRID_SIZE and 0 <= ty < GRID_SIZE):
                    continue
                if ag.unit_type == "crew" and abs(ox) + abs(oy) > 1:
                    continue
                if mode == "FIREBREAK":
                    if cells[ty, tx] in (STATE_UNBURNED, STATE_BURNING):
                        cells[ty, tx] = STATE_FIREBREAK
                        burn_age[ty, tx] = 0
                        ag.capacity -= 1
                        ag.resource_used += 1
                else:
                    if cells[ty, tx] == STATE_BURNING:
                        cells[ty, tx] = STATE_FIREBREAK
                        burn_age[ty, tx] = 0
                        ag.capacity -= 1
                        ag.resource_used += 1


def _handle_cooldown(ag: AgentUnit) -> bool:
    """Update unit cooldown/refill state. Returns True if unit is unavailable this tick."""
    if ag.cooldown > 0:
        ag.cooldown -= 1
        if ag.cooldown == 0:
            ag.capacity = ag.max_capacity
            ag.status = "IDLE"
        else:
            ag.status = "COOLDOWN"
        return True
    if ag.capacity <= 0:
        ag.cooldown = ag.cooldown_ticks
        ag.status = "COOLDOWN"
        ag.target = None
        ag.path = []
        return True
    return False


class BaselineDispatcher:
    """Greedy nearest-active-fire-cell dispatcher."""

    name = "baseline"

    def dispatch(
        self,
        state: SimulationState,
        terrain: TerrainData,
        wind_dir_deg: float,
        wind_speed_ms: float,
    ) -> None:
        burning_ys, burning_xs = np.where(state.cells == STATE_BURNING)
        burning = list(zip(burning_xs.tolist(), burning_ys.tolist()))
        claimed: set[tuple[int, int]] = set()

        for ag in state.agents:
            if _handle_cooldown(ag):
                continue

            chosen: tuple[int, int] | None = None
            best_dist = float("inf")
            for bx, by in burning:
                if (bx, by) in claimed:
                    continue
                d = math.hypot(bx - ag.x, by - ag.y)
                if d < best_dist:
                    best_dist = d
                    chosen = (bx, by)

            if chosen is None:
                ag.status = "IDLE"
                ag.target = None
                ag.path = []
                continue

            claimed.add(chosen)
            _apply_unit_action(ag, chosen[0], chosen[1], "SUPPRESS", state.cells, state.burn_age)


class OptimizedDispatcher:
    """Risk-weighted rolling-horizon dispatcher using linear_sum_assignment + proactive firebreaks."""

    name = "optimized"

    def dispatch(
        self,
        state: SimulationState,
        terrain: TerrainData,
        wind_dir_deg: float,
        wind_speed_ms: float,
    ) -> None:
        wx, wy = wind_from_to_vector(wind_dir_deg)
        p_new_30m = state.risk30

        burning_ys, burning_xs = np.where(state.cells == STATE_BURNING)
        frontier_mask = (state.cells == STATE_UNBURNED) & (p_new_30m > 0.30)
        front_ys, front_xs = np.where(frontier_mask)

        candidates: list[tuple[int, int, str, float]] = []

        frontier_scored: list[tuple[float, int, int]] = []
        for fy, fx in zip(front_ys.tolist(), front_xs.tolist()):
            downwind_x = max(0, min(GRID_SIZE - 1, int(round(fx + wx * 2))))
            downwind_y = max(0, min(GRID_SIZE - 1, int(round(fy + wy * 2))))
            downwind_exp = float(terrain.fuel[downwind_y, downwind_x]) + float(p_new_30m[downwind_y, downwind_x])
            slope_bonus = 0.6 if float(terrain.slope[fy, fx]) > 25.0 else 0.0
            score = float(p_new_30m[fy, fx]) * 2.5 + float(terrain.fuel[fy, fx]) * 1.4 + downwind_exp + slope_bonus
            frontier_scored.append((score, fx, fy))
        frontier_scored.sort(reverse=True)
        for score, fx, fy in frontier_scored[:24]:
            candidates.append((fx, fy, "FIREBREAK", score))

        burning_scored: list[tuple[float, int, int]] = []
        for by, bx in zip(burning_ys.tolist(), burning_xs.tolist()):
            ahead_x = max(0, min(GRID_SIZE - 1, int(round(bx + wx * 2))))
            ahead_y = max(0, min(GRID_SIZE - 1, int(round(by + wy * 2))))
            score = float(terrain.fuel[ahead_y, ahead_x]) * 2.0 + float(p_new_30m[ahead_y, ahead_x]) * 2.2
            burning_scored.append((score, bx, by))
        burning_scored.sort(reverse=True)
        for score, bx, by in burning_scored[:24]:
            candidates.append((bx, by, "SUPPRESS", score))

        available_agents = [ag for ag in state.agents if not _handle_cooldown(ag)]
        if not available_agents or not candidates:
            for ag in available_agents:
                ag.status = "IDLE"
                ag.target = None
                ag.path = []
            return

        cost_matrix = np.full((len(available_agents), len(candidates)), 1e6, dtype=np.float64)
        for i, ag in enumerate(available_agents):
            for j, (tx, ty, mode, val) in enumerate(candidates):
                if ag.unit_type == "aerial" and mode == "FIREBREAK":
                    role_bonus = -0.5
                elif ag.unit_type != "aerial" and mode == "FIREBREAK":
                    role_bonus = 1.2
                else:
                    role_bonus = 0.2
                dist = math.hypot(tx - ag.x, ty - ag.y)
                travel_penalty = dist / max(1.0, float(ag.speed)) * 0.18
                cost_matrix[i, j] = -(val + role_bonus - travel_penalty)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r_idx, c_idx in zip(row_ind.tolist(), col_ind.tolist()):
            ag = available_agents[r_idx]
            tx, ty, mode, _ = candidates[c_idx]
            _apply_unit_action(ag, tx, ty, mode, state.cells, state.burn_age)


def step_simulation_pair(
    baseline_state: SimulationState,
    optimized_state: SimulationState,
    terrain: TerrainData,
    wind_dir_deg: float,
    wind_speed_ms: float,
    seed: int,
) -> None:
    """Advance both Baseline and Optimized simulations by 1 tick under identical RNG draws."""
    next_tick = baseline_state.tick + 1
    shared_rng = np.random.default_rng(seed + next_tick * 7919)
    rng_values = shared_rng.random((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    base_disp = BaselineDispatcher()
    opt_disp = OptimizedDispatcher()

    for state, disp in ((baseline_state, base_disp), (optimized_state, opt_disp)):
        state.risk30, state.risk60 = compute_risk_fields(state.cells, terrain, wind_dir_deg, wind_speed_ms)
        disp.dispatch(state, terrain, wind_dir_deg, wind_speed_ms)
        state.cells, state.burn_age = step_fire_ca(
            state.cells,
            state.burn_age,
            terrain,
            wind_dir_deg,
            wind_speed_ms,
            rng_values=rng_values,
        )
        state.risk30, state.risk60 = compute_risk_fields(state.cells, terrain, wind_dir_deg, wind_speed_ms)
        state.tick = next_tick
        if state.active_cells == 0 and state.containment_tick is None:
            state.containment_tick = next_tick

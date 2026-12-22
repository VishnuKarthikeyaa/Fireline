"""NHESS-inspired 64x64 Cellular Automata wildfire physics and risk projection."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .adapter import (
    CELL_METERS,
    GRID_SIZE,
    STATE_BURNED,
    STATE_BURNING,
    STATE_UNBURNED,
    TerrainData,
)

# Precomputed 8-neighbor offsets: (dx, dy, dist, dir_x, dir_y, diag_penalty)
_NEIGHBORS: list[tuple[int, int, float, float, float, float]] = []
for _dy in (-1, 0, 1):
    for _dx in (-1, 0, 1):
        if _dx == 0 and _dy == 0:
            continue
        _dist = math.sqrt(_dx * _dx + _dy * _dy)
        _NEIGHBORS.append((_dx, _dy, _dist, _dx / _dist, _dy / _dist, 1.25 if _dist > 1.0 else 1.0))


def wind_from_to_vector(wind_from_deg: float) -> tuple[float, float]:
    """Convert meteorological wind_from_deg (0=N, 90=E, 180=S, 270=W) to downwind propagation (wx, wy)."""
    # Wind blowing FROM wind_from_deg blows TOWARD (wind_from_deg + 180)
    # Compass azimuth: 0=N -> (0, -1), 90=E -> (1, 0), 180=S -> (0, 1), 270=W -> (-1, 0)
    toward_rad = math.radians((wind_from_deg + 180.0) % 360.0)
    wx = math.sin(toward_rad)
    wy = -math.cos(toward_rad)
    return wx, wy


def step_fire_ca(
    cells: np.ndarray,
    burn_age: np.ndarray,
    terrain: TerrainData,
    wind_dir_deg: float,
    wind_speed_ms: float,
    rng_values: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance fire state by one 10-minute CA tick using wind, slope, and fuel."""
    if rng_values is None:
        gen = rng if rng is not None else np.random.default_rng()
        rng_values = gen.random((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    next_cells = cells.copy()
    next_age = burn_age.copy()
    wx, wy = wind_from_to_vector(wind_dir_deg)

    c1 = 0.045
    c2 = 0.131

    burning_ys, burning_xs = np.where(cells == STATE_BURNING)
    for y, x in zip(burning_ys.tolist(), burning_xs.tolist()):
        age = int(burn_age[y, x]) + 1
        next_age[y, x] = age
        if age > 3:
            next_cells[y, x] = STATE_BURNED

        elev_src = float(terrain.elevation[y, x])
        for dx, dy, dist, dir_x, dir_y, diag_pen in _NEIGHBORS:
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= GRID_SIZE or ny < 0 or ny >= GRID_SIZE:
                continue
            if cells[ny, nx] != STATE_UNBURNED:
                continue

            cos_theta = dir_x * wx + dir_y * wy
            p_wind = math.exp(wind_speed_ms * (c1 + c2 * (cos_theta - 1.0)))

            dz = float(terrain.elevation[ny, nx]) - elev_src
            slope_deg = math.degrees(math.atan(dz / (dist * CELL_METERS)))
            a_s = 0.095 if slope_deg > 25.0 else 0.068
            p_slope = math.exp(a_s * max(-20.0, min(45.0, slope_deg)))

            p_base = 0.24 * float(terrain.fuel[ny, nx]) * (1.12 - float(terrain.moisture[ny, nx]))
            p_spread = min(0.95, (p_base * p_wind * p_slope) / diag_pen)

            if float(rng_values[ny, nx]) < p_spread:
                next_cells[ny, nx] = STATE_BURNING
                next_age[ny, nx] = 1

    return next_cells, next_age


def compute_risk_fields(
    cells: np.ndarray,
    terrain: TerrainData,
    wind_dir_deg: float,
    wind_speed_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical 30-minute and 60-minute spread risk matrices (64x64)."""
    risk30 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    risk60 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    burning_ys, burning_xs = np.where(cells == STATE_BURNING)
    if len(burning_xs) == 0:
        return risk30, risk60

    wx, wy = wind_from_to_vector(wind_dir_deg)
    wind_boost = 1.0 + wind_speed_ms / 12.0
    r30_max = min(8, math.ceil(3.5 * wind_boost))
    r60_max = min(13, math.ceil(6.5 * wind_boost))

    for by, bx in zip(burning_ys.tolist(), burning_xs.tolist()):
        y0, y1 = max(0, by - r60_max), min(GRID_SIZE, by + r60_max + 1)
        x0, x1 = max(0, bx - r60_max), min(GRID_SIZE, bx + r60_max + 1)

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = (xx - bx).astype(np.float32)
        dy = (yy - by).astype(np.float32)
        dist = np.sqrt(dx * dx + dy * dy)

        sub_cells = cells[y0:y1, x0:x1]
        valid = (sub_cells == STATE_UNBURNED) & (dist > 0.0) & (dist <= r60_max)
        if not np.any(valid):
            continue

        dot = np.zeros_like(dist)
        dot[valid] = (dx[valid] * wx + dy[valid] * wy) / dist[valid]
        align = np.exp(0.75 * (dot - 0.15) * (wind_speed_ms / 10.0))

        sub_slope = terrain.slope[y0:y1, x0:x1]
        slope_factor = np.where(sub_slope > 25.0, 1.35, 1.0 + sub_slope / 60.0)
        fuel_factor = terrain.fuel[y0:y1, x0:x1] * (1.15 - terrain.moisture[y0:y1, x0:x1])

        p60 = np.minimum(0.98, (align * slope_factor * fuel_factor * 2.2) / (dist + 0.6))
        p60 = np.where(valid, p60, 0.0)
        risk60[y0:y1, x0:x1] = np.maximum(risk60[y0:y1, x0:x1], p60)

        valid30 = valid & (dist <= r30_max)
        p30 = np.minimum(0.96, (align * slope_factor * fuel_factor * 1.8) / (dist + 0.35))
        p30 = np.where(valid30, p30, 0.0)
        risk30[y0:y1, x0:x1] = np.maximum(risk30[y0:y1, x0:x1], p30)

    return risk30, risk60


def roll_forward_belief(
    seed_cells: np.ndarray,
    event_step: int,
    target_step: int,
    terrain: TerrainData,
    weather_by_step: Mapping[int, tuple[float, float]],
    default_weather: tuple[float, float],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Roll a stale cell observation from event_step forward to target_step via CA."""
    cells = seed_cells.copy()
    burn_age = np.where(cells == STATE_BURNING, 1, 0).astype(np.uint8)
    gen = rng if rng is not None else np.random.default_rng(1000 + event_step)

    for step in range(max(0, event_step), max(0, target_step)):
        wind_dir, wind_spd = weather_by_step.get(step, default_weather)
        cells, burn_age = step_fire_ca(cells, burn_age, terrain, wind_dir, wind_spd, rng=gen)

    return cells

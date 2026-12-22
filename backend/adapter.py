"""Data-agnostic terrain, scenario, and CSV ingestion adapter for FIRELINE TWIN."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

GRID_SIZE = 64
CELL_METERS = 100.0
CELL_HECTARES = 1.0
MAX_TICKS = 72

STATE_UNBURNED = 0
STATE_BURNING = 1
STATE_BURNED = 2
STATE_FIREBREAK = 3
STATE_NONFLAMMABLE = 4

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def cell_id_to_xy(cell_id: str) -> tuple[int, int]:
    """Convert cell_id (e.g. 'C2015') to (x, y) grid coordinates."""
    idx = int(cell_id.strip()[1:])
    return idx % GRID_SIZE, idx // GRID_SIZE


def xy_to_cell_id(x: int, y: int) -> str:
    """Convert (x, y) grid coordinates to canonical cell_id."""
    return f"C{y * GRID_SIZE + x:04d}"


def load_csv(filename: str) -> list[dict[str, str]]:
    """Load a CSV file from the project data directory (supports relative subpaths)."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_scenarios() -> dict[str, dict[str, Any]]:
    """Load scenarios from scenario_catalog.csv."""
    rows = load_csv("scenario_catalog.csv")
    scenarios: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = r["scenario_id"]
        ix, iy = cell_id_to_xy(r["initial_ignition_cell"])
        scenarios[sid] = {
            "id": sid,
            "split": r["split"],
            "initial_step": int(r["initial_step"]),
            "last_truth_step": int(r["last_truth_step"]),
            "initial_ignition_cell": r["initial_ignition_cell"],
            "ignitions": [(ix, iy)],
            "default_wind_dir": 210.0,
            "default_wind_speed": 10.0,
        }
    return scenarios


SCENARIOS: dict[str, dict[str, Any]] = _load_scenarios()


@dataclass
class TerrainData:
    """Canonical 64x64 terrain and sensor-mask representation."""

    elevation: np.ndarray
    slope: np.ndarray
    fuel: np.ndarray
    moisture: np.ndarray
    non_flammable: np.ndarray
    land_cover: list[list[str]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize terrain layers to JSON-compatible nested lists."""
        return {
            "grid_size": GRID_SIZE,
            "cell_meters": CELL_METERS,
            "elevation": np.round(self.elevation, 1).tolist(),
            "slope": np.round(self.slope, 2).tolist(),
            "fuel": np.round(self.fuel, 3).tolist(),
            "moisture": np.round(self.moisture, 3).tolist(),
            "non_flammable": self.non_flammable.astype(int).tolist(),
        }


def _impute_missing(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Impute missing/sentinel cells using nearest valid neighbor (EDT)."""
    if np.all(valid_mask):
        return arr
    if not np.any(valid_mask):
        return np.zeros_like(arr)
    _, indices = distance_transform_edt(~valid_mask, return_indices=True)
    return arr[indices[0], indices[1]]


_CACHED_TERRAIN: TerrainData | None = None


def _safe_float(val: str) -> float | None:
    """Parse float safely, returning None for empty or invalid strings."""
    s = val.strip()
    if not s:
        return None
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except ValueError:
        return None


def load_terrain() -> TerrainData:
    """Load, deduplicate, unit-normalize, and impute core_reference/terrain.csv into 64x64 arrays."""
    global _CACHED_TERRAIN
    if _CACHED_TERRAIN is not None:
        return _CACHED_TERRAIN

    rows = load_csv("core_reference/terrain.csv")

    elev = np.full((GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    fuel = np.full((GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    moist = np.full((GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    non_flam = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    land_cover = [["grass" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    for r in rows:
        cid = r["cell_id"].strip()
        if not cid:
            continue
        x, y = cell_id_to_xy(cid)
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            continue

        ev = _safe_float(r["elevation"])
        if ev is not None and ev > -900.0 and np.isnan(elev[y, x]):
            if r["elevation_unit"].strip().lower() == "ft":
                ev *= 0.3048
            elev[y, x] = ev

        fv = _safe_float(r["fuel_density"])
        if fv is not None and 0.0 <= fv <= 1.0 and np.isnan(fuel[y, x]):
            fuel[y, x] = fv

        mv = _safe_float(r["fuel_moisture"])
        if mv is not None and 0.0 <= mv <= 1.0 and np.isnan(moist[y, x]):
            moist[y, x] = mv

        lc = r["land_cover"].strip().lower()
        if lc:
            land_cover[y][x] = lc
            if lc in ("rock", "water", "urban"):
                non_flam[y, x] = 1

    elev = _impute_missing(elev, ~np.isnan(elev))
    fuel = _impute_missing(fuel, ~np.isnan(fuel))
    moist = _impute_missing(moist, ~np.isnan(moist))
    fuel[non_flam == 1] = 0.0

    dz_dy, dz_dx = np.gradient(elev, CELL_METERS)
    grad = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy)
    slope = np.minimum(60.0, np.degrees(np.arctan(grad))).astype(np.float32)

    _CACHED_TERRAIN = TerrainData(
        elevation=elev,
        slope=slope,
        fuel=fuel,
        moisture=moist,
        non_flammable=non_flam,
        land_cover=land_cover,
    )
    return _CACHED_TERRAIN


def generate_terrain(seed: int = 202601, scenario_id: str = "CAL01") -> TerrainData:
    """Return the canonical 64x64 terrain loaded from core_reference/terrain.csv."""
    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario_id}'. Expected one of {list(SCENARIOS)}")
    return load_terrain()


def create_initial_grid(terrain: TerrainData, scenario_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Create initial 64x64 cell state and burn_age arrays from scenario_catalog.csv."""
    cells = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    burn_age = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    cells[terrain.non_flammable == 1] = STATE_NONFLAMMABLE

    for ix, iy in SCENARIOS[scenario_id]["ignitions"]:
        if 0 <= ix < GRID_SIZE and 0 <= iy < GRID_SIZE and cells[iy, ix] == STATE_UNBURNED:
            cells[iy, ix] = STATE_BURNING
            burn_age[iy, ix] = 1

    return cells, burn_age


def build_canonical_tensor() -> tuple[np.ndarray, dict[str, Any]]:
    """Ingest terrain.csv, weather.csv, and resources.csv into an (8, 64, 64) float32 tensor."""
    terrain = load_terrain()
    terrain_rows = load_csv("core_reference/terrain.csv")
    weather_rows = load_csv("core_reference/weather.csv")
    resource_rows = load_csv("core_reference/resources.csv")

    wind_speeds: list[float] = []
    wind_dirs: list[float] = []
    dropped_weather = 0
    for r in weather_rows:
        spd = _safe_float(r["wind_speed"])
        wdir = _safe_float(r["wind_from_deg"])
        if spd is None or wdir is None or not (0.0 <= wdir <= 360.0) or spd < 0.0:
            dropped_weather += 1
            continue
        if r["speed_unit"].strip().lower() == "km/h":
            spd /= 3.6
        wind_speeds.append(spd)
        wind_dirs.append(wdir)

    mean_spd = float(np.mean(wind_speeds)) if wind_speeds else 10.0
    mean_dir = float(np.mean(wind_dirs)) if wind_dirs else 210.0

    resource_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for r in resource_rows:
        rx, ry = cell_id_to_xy(r["start_cell"])
        if 0 <= rx < GRID_SIZE and 0 <= ry < GRID_SIZE:
            resource_grid[ry, rx] = float(r["capacity_cells"])

    tensor = np.stack(
        [
            terrain.elevation.astype(np.float32),
            terrain.slope.astype(np.float32),
            terrain.fuel.astype(np.float32),
            terrain.moisture.astype(np.float32),
            terrain.non_flammable.astype(np.float32),
            np.full((GRID_SIZE, GRID_SIZE), mean_spd, dtype=np.float32),
            np.full((GRID_SIZE, GRID_SIZE), mean_dir, dtype=np.float32),
            resource_grid,
        ],
        axis=0,
    ).astype(np.float32)

    audit_log = {
        "terrain_rows_raw": len(terrain_rows),
        "terrain_duplicates_removed": max(0, len(terrain_rows) - GRID_SIZE * GRID_SIZE),
        "weather_rows_raw": len(weather_rows),
        "weather_corrupt_dropped": dropped_weather,
        "resources_loaded": len(resource_rows),
        "tensor_shape": list(tensor.shape),
        "tensor_dtype": str(tensor.dtype),
        "nan_count": int(np.isnan(tensor).sum()),
        "inf_count": int(np.isinf(tensor).sum()),
    }
    return tensor, audit_log

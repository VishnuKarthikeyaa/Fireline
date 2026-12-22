"""FastAPI server for FIRELINE TWIN simulation, blackout reconstruction, and comparison."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .adapter import (
    MAX_TICKS,
    SCENARIOS,
    TerrainData,
    create_initial_grid,
    load_terrain,
)
from .agents import SimulationState, load_fleet_from_csv, step_simulation_pair
from .blackout import reconstruct_and_forecast
from .intelligence import generate_sitrep_report
from .physics import compute_risk_fields, wind_from_to_vector
from .rag_agent import OfflineRagAgent
from .tactical_ext import TacticalExtensionState, compute_wui_risk

app = FastAPI(title="FIRELINE TWIN Backend", version="1.0.0")

_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
_allowed_origins = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"https://.*\.netlify\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Lightweight health check endpoint for Render."""
    return {"status": "ok"}


@dataclass
class SessionContext:
    """In-memory active simulation session for synchronized Baseline vs Optimized comparison."""

    scenario: str
    seed: int
    terrain: TerrainData
    wind_dir_deg: float
    wind_speed_ms: float
    wind_shifted: bool
    baseline: SimulationState
    optimized: SimulationState


_SESSION: SessionContext | None = None
_TACTICAL = TacticalExtensionState()
_RAG_AGENT = OfflineRagAgent()


class StepRequest(BaseModel):
    """Optional overrides when advancing the simulation by 1 tick."""

    wind_shift_deg: float | None = None
    wind_speed_ms: float | None = None


def _init_session(scenario: str, seed: int) -> SessionContext:
    if scenario not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown scenario '{scenario}'")

    sc = SCENARIOS[scenario]
    terrain = load_terrain()
    w_dir = float(sc["default_wind_dir"])
    w_spd = float(sc["default_wind_speed"])

    b_cells, b_age = create_initial_grid(terrain, scenario)
    o_cells, o_age = b_cells.copy(), b_age.copy()

    r30, r60 = compute_risk_fields(b_cells, terrain, w_dir, w_spd)

    baseline = SimulationState(
        cells=b_cells,
        burn_age=b_age,
        risk30=r30.copy(),
        risk60=r60.copy(),
        agents=load_fleet_from_csv(),
    )
    optimized = SimulationState(
        cells=o_cells,
        burn_age=o_age,
        risk30=r30.copy(),
        risk60=r60.copy(),
        agents=load_fleet_from_csv(),
    )
    ctx = SessionContext(
        scenario=scenario,
        seed=seed,
        terrain=terrain,
        wind_dir_deg=w_dir,
        wind_speed_ms=w_spd,
        wind_shifted=False,
        baseline=baseline,
        optimized=optimized,
    )
    wx, wy = wind_from_to_vector(w_dir)
    _TACTICAL.init_session(
        terrain,
        scenario,
        w_dir,
        w_spd,
        baseline,
        optimized,
        wx * w_spd,
        wy * w_spd,
    )
    return ctx


@app.get("/api/init/{scenario}")
def api_init(scenario: str, seed: int = Query(default=202601)) -> dict[str, Any]:
    """Initialize terrain and synchronized Baseline + Optimized grids for a scenario."""
    global _SESSION
    _SESSION = _init_session(scenario, seed)
    wx, wy = wind_from_to_vector(_SESSION.wind_dir_deg)
    return {
        "scenario": SCENARIOS[scenario],
        "seed": seed,
        "wind_dir_deg": _SESSION.wind_dir_deg,
        "wind_speed_ms": _SESSION.wind_speed_ms,
        "terrain": _SESSION.terrain.to_dict(),
        "baseline": _SESSION.baseline.to_dict(),
        "optimized": _SESSION.optimized.to_dict(),
        "manual": _TACTICAL.manual_sim.to_dict() if _TACTICAL.manual_sim else None,
        "wui": compute_wui_risk(
            _SESSION.optimized.cells,
            wx * _SESSION.wind_speed_ms,
            wy * _SESSION.wind_speed_ms,
            0,
        ),
    }


@app.post("/api/step")
def api_step(req: StepRequest | None = None) -> dict[str, Any]:
    """Advance both Baseline and Optimized simulations by 1 tick (10 minutes)."""
    global _SESSION
    if _SESSION is None:
        _SESSION = _init_session("BLIND02", 202601)

    if _SESSION.baseline.tick >= MAX_TICKS:
        return {
            "tick": _SESSION.baseline.tick,
            "max_ticks_reached": True,
            "wind_dir_deg": _SESSION.wind_dir_deg,
            "wind_speed_ms": _SESSION.wind_speed_ms,
            "baseline": _SESSION.baseline.to_dict(),
            "optimized": _SESSION.optimized.to_dict(),
        }

    if req is not None:
        if req.wind_shift_deg is not None:
            _SESSION.wind_dir_deg = (_SESSION.wind_dir_deg + req.wind_shift_deg) % 360.0
            _SESSION.wind_shifted = True
        if req.wind_speed_ms is not None:
            _SESSION.wind_speed_ms = float(req.wind_speed_ms)

    step_simulation_pair(
        _SESSION.baseline,
        _SESSION.optimized,
        _SESSION.terrain,
        _SESSION.wind_dir_deg,
        _SESSION.wind_speed_ms,
        _SESSION.seed,
    )
    _TACTICAL.step_manual(
        _SESSION.terrain,
        _SESSION.wind_dir_deg,
        _SESSION.wind_speed_ms,
        _SESSION.seed,
        _SESSION.optimized.tick,
    )
    wx, wy = wind_from_to_vector(_SESSION.wind_dir_deg)
    _TACTICAL.record_snapshot(
        _SESSION.optimized.tick,
        _SESSION.baseline,
        _SESSION.optimized,
        wx * _SESSION.wind_speed_ms,
        wy * _SESSION.wind_speed_ms,
    )

    return {
        "tick": _SESSION.baseline.tick,
        "sim_minutes": _SESSION.baseline.tick * 10,
        "max_ticks_reached": _SESSION.baseline.tick >= MAX_TICKS,
        "wind_dir_deg": _SESSION.wind_dir_deg,
        "wind_speed_ms": _SESSION.wind_speed_ms,
        "wind_shifted": _SESSION.wind_shifted,
        "baseline": _SESSION.baseline.to_dict(),
        "optimized": _SESSION.optimized.to_dict(),
        "manual": _TACTICAL.manual_sim.to_dict() if _TACTICAL.manual_sim else None,
        "wui": compute_wui_risk(
            _SESSION.optimized.cells,
            wx * _SESSION.wind_speed_ms,
            wy * _SESSION.wind_speed_ms,
            _SESSION.optimized.tick,
        ),
    }


@app.get("/api/blackout/{scenario}/{checkpoint}")
def api_blackout(scenario: str, checkpoint: int, seed: int = Query(default=202601)) -> dict[str, Any]:
    """Return reconstructed belief state and 30m/60m forecasts at a causal checkpoint."""
    if scenario not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown scenario '{scenario}'")
    terrain = _SESSION.terrain if (_SESSION and _SESSION.scenario == scenario) else None
    return reconstruct_and_forecast(scenario=scenario, checkpoint=checkpoint, seed=seed, terrain=terrain)


@app.get("/api/compare")
def api_compare() -> dict[str, Any]:
    """Return burned area, containment time, travel distance, and resource deltas."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized. Call GET /api/init/{scenario} first.")

    base = _SESSION.baseline
    opt = _SESSION.optimized

    base_burned = base.burned_cells
    opt_burned = opt.burned_cells
    burned_delta = opt_burned - base_burned
    burned_saved_pct = round(((base_burned - opt_burned) / base_burned) * 100.0, 2) if base_burned > 0 else 0.0

    base_contain_min = base.containment_tick * 10 if base.containment_tick is not None else None
    opt_contain_min = opt.containment_tick * 10 if opt.containment_tick is not None else None
    contain_delta_min = (
        (opt_contain_min - base_contain_min)
        if (opt_contain_min is not None and base_contain_min is not None)
        else None
    )

    return {
        "scenario": _SESSION.scenario,
        "seed": _SESSION.seed,
        "tick": base.tick,
        "sim_minutes": base.tick * 10,
        "baseline": {
            "burned_area_ha": base_burned,
            "active_fire_cells": base.active_cells,
            "contained_cells": base.contained_cells,
            "containment_time_ticks": base.containment_tick,
            "containment_time_min": base_contain_min,
            "travel_distance_km": round(base.total_distance_km, 2),
            "resource_used": base.total_resource_used,
        },
        "optimized": {
            "burned_area_ha": opt_burned,
            "active_fire_cells": opt.active_cells,
            "contained_cells": opt.contained_cells,
            "containment_time_ticks": opt.containment_tick,
            "containment_time_min": opt_contain_min,
            "travel_distance_km": round(opt.total_distance_km, 2),
            "resource_used": opt.total_resource_used,
        },
        "deltas": {
            "burned_area_ha_delta": burned_delta,
            "burned_area_saved_pct": burned_saved_pct,
            "containment_time_min_delta": contain_delta_min,
            "travel_distance_km_delta": round(opt.total_distance_km - base.total_distance_km, 2),
            "resource_used_delta": opt.total_resource_used - base.total_resource_used,
        },
    }


class CopilotRequest(BaseModel):
    """Natural-language tactical copilot prompt."""

    question: str = "Summarize current containment status."


@app.get("/api/explain/{x}/{y}")
def api_explain(x: int, y: int) -> dict[str, Any]:
    """Explain local terrain, fuel, and 30m/60m fire risk drivers for cell (x, y)."""
    if not (0 <= x < 64 and 0 <= y < 64):
        raise HTTPException(status_code=400, detail="Coordinates must be in [0, 63]")
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")

    t = _SESSION.terrain
    opt = _SESSION.optimized
    return {
        "cell": [x, y],
        "elevation_m": round(float(t.elevation[y, x]), 1),
        "slope_deg": round(float(t.slope[y, x]), 2),
        "fuel_density": round(float(t.fuel[y, x]), 3),
        "fuel_moisture": round(float(t.moisture[y, x]), 3),
        "land_cover": t.land_cover[y][x],
        "state": int(opt.cells[y, x]),
        "risk_30m": round(float(opt.risk30[y, x]), 4),
        "risk_60m": round(float(opt.risk60[y, x]), 4),
        "wind_from_deg": _SESSION.wind_dir_deg,
        "wind_speed_ms": _SESSION.wind_speed_ms,
    }


@app.post("/api/copilot")
def api_copilot(req: CopilotRequest) -> dict[str, Any]:
    """Return a concise tactical recommendation grounded in the live simulation state."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")

    base = _SESSION.baseline
    opt = _SESSION.optimized
    saved = base.burned_cells - opt.burned_cells
    return {
        "question": req.question,
        "scenario": _SESSION.scenario,
        "tick": opt.tick,
        "answer": (
            f"At T={opt.tick} ({opt.tick * 10}m) in {_SESSION.scenario}, Optimized has "
            f"{opt.burned_cells} ha burned ({opt.active_cells} active, {opt.contained_cells} firebreaks) "
            f"vs Baseline {base.burned_cells} ha (delta {saved:+d} ha saved). "
            f"Wind is {round(_SESSION.wind_dir_deg, 1)}° at {round(_SESSION.wind_speed_ms, 1)} m/s."
        ),
    }


@app.get("/api/report")
def api_report() -> dict[str, Any]:
    """Generate a structured mission report summarizing Baseline vs Optimized performance."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")

    cmp_data = api_compare()
    wx, wy = wind_from_to_vector(_SESSION.wind_dir_deg)
    wui_status = compute_wui_risk(
        _SESSION.optimized.cells,
        wx * _SESSION.wind_speed_ms,
        wy * _SESSION.wind_speed_ms,
        _SESSION.optimized.tick,
    )
    return generate_sitrep_report(
        scenario=_SESSION.scenario,
        tick=_SESSION.optimized.tick,
        wind_dir_deg=_SESSION.wind_dir_deg,
        wind_speed_ms=_SESSION.wind_speed_ms,
        wind_shifted=_SESSION.wind_shifted,
        cmp_data=cmp_data,
        wui_status=wui_status,
        fleet=[a.to_dict() for a in _SESSION.optimized.agents],
    )


class CustomFirebreakRequest(BaseModel):
    """Manual firebreak injection payload."""

    cells: list[list[int]]
    target_sim: Literal["manual", "optimized"] = "manual"


@app.get("/api/wui")
def api_wui() -> dict[str, Any]:
    """Return WUI zone Time-To-Impact (TTI) and evacuation vectors for the live simulation."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
    wx, wy = wind_from_to_vector(_SESSION.wind_dir_deg)
    return compute_wui_risk(
        _SESSION.optimized.cells,
        wx * _SESSION.wind_speed_ms,
        wy * _SESSION.wind_speed_ms,
        _SESSION.optimized.tick,
    )


@app.post("/api/firebreak/custom")
def api_firebreak_custom(req: CustomFirebreakRequest) -> dict[str, Any]:
    """Inject up to 25 manual firebreak cells onto unburned cells in manual or optimized sim."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
    try:
        return _TACTICAL.inject_firebreaks(req.cells, req.target_sim, _SESSION.optimized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/history/range")
def api_history_range() -> dict[str, Any]:
    """Return available tick bounds stored in the 120-tick history ring buffer."""
    return _TACTICAL.get_range()


@app.get("/api/history/{tick}")
def api_history_tick(tick: int) -> dict[str, Any]:
    """Retrieve a past tick snapshot instantaneously for lossless timeline scrubbing."""
    snap = _TACTICAL.get_snapshot(tick)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot for tick {tick} not found in ring buffer.")
    return snap


class RagIngestRequest(BaseModel):
    """Runtime SOP/rule ingestion payload."""

    title: str
    content: str


class RagReasonRequest(BaseModel):
    """Tactical RAG reasoning query."""

    query: str
    unit_id: str | None = None


@app.post("/api/rag/ingest")
def api_rag_ingest(req: RagIngestRequest) -> dict[str, Any]:
    """Append a new SOP/calibration document to /data/rag_kb/ and re-index TF-IDF."""
    if not req.title.strip() or not req.content.strip():
        raise HTTPException(status_code=400, detail="Both title and content are required.")
    return _RAG_AGENT.ingest_document(req.title, req.content)


@app.post("/api/rag/reason")
def api_rag_reason(req: RagReasonRequest) -> dict[str, Any]:
    """Retrieve top SOP citations and recommend a calibrated pathway & resource plan."""
    if _SESSION is None:
        raise HTTPException(status_code=400, detail="Simulation not initialized. Call GET /api/init/{scenario} first.")
    wx, wy = wind_from_to_vector(_SESSION.wind_dir_deg)
    wui_status = compute_wui_risk(
        _SESSION.optimized.cells,
        wx * _SESSION.wind_speed_ms,
        wy * _SESSION.wind_speed_ms,
        _SESSION.optimized.tick,
    )
    return _RAG_AGENT.reason(
        query=req.query,
        unit_id=req.unit_id,
        sim_state=_SESSION.optimized,
        terrain=_SESSION.terrain,
        wind_dir_deg=_SESSION.wind_dir_deg,
        wind_speed_ms=_SESSION.wind_speed_ms,
        wui_status=wui_status,
    )

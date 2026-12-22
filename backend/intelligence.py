"""Sitrep executive summary generator powered by Adaption AI with deterministic Markdown fallback."""

from __future__ import annotations

import json
from typing import Any

from .adaption_client import generate_tactical_response


def _build_offline_markdown(
    scenario: str,
    tick: int,
    wind_dir_deg: float,
    wind_speed_ms: float,
    wind_shifted: bool,
    cmp_data: dict[str, Any],
    wui_status: dict[str, Any],
    fleet: list[dict[str, Any]],
) -> str:
    """Deterministic structured Markdown sitrep when Adaption AI is offline."""
    opt = cmp_data["optimized"]
    base = cmp_data["baseline"]
    deltas = cmp_data["deltas"]
    zones = wui_status.get("zones", [])
    evac_zones = [z["name"] for z in zones if z["status"] == "EVACUATE"]
    prep_zones = [z["name"] for z in zones if z["status"] == "PREPARE"]

    lines = [
        f"## Situation Report — {scenario} (T={tick}, {tick * 10} min)",
        "",
        "### Operational Summary",
        (
            f"- **Containment Delta:** Optimized burned `{opt['burned_area_ha']} ha` vs "
            f"Baseline `{base['burned_area_ha']} ha` (`{deltas['burned_area_saved_pct']}%` saved)."
        ),
        (
            f"- **Atmospheric State:** Wind from `{round(wind_dir_deg, 1)}°` at "
            f"`{round(wind_speed_ms, 1)} m/s` (Shift active: `{wind_shifted}`)."
        ),
        (
            f"- **WUI Alert Level:** `{wui_status.get('highest_alert', 'SAFE')}` "
            f"(Evacuate: `{', '.join(evac_zones) or 'None'}`, "
            f"Prepare: `{', '.join(prep_zones) or 'None'}`)."
        ),
        f"- **Fleet Status:** `{len(fleet)}` units active (`{opt['contained_cells']}` firebreaks cut).",
    ]
    return "\n".join(lines)


def generate_sitrep_report(
    scenario: str,
    tick: int,
    wind_dir_deg: float,
    wind_speed_ms: float,
    wind_shifted: bool,
    cmp_data: dict[str, Any],
    wui_status: dict[str, Any],
    fleet: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate structured Sitrep with Adaption AI executive summary or offline Markdown fallback."""
    offline_md = _build_offline_markdown(
        scenario,
        tick,
        wind_dir_deg,
        wind_speed_ms,
        wind_shifted,
        cmp_data,
        wui_status,
        fleet,
    )

    system_prompt = (
        "You are an incident command chief writing a concise executive wildfire Sitrep in Markdown. "
        "Summarize containment KPIs, wind-shift impact, WUI evacuation posture, and fleet readiness "
        "in 4-6 crisp bullet points using only the provided telemetry."
    )
    user_context = json.dumps({
        "scenario": scenario,
        "tick": tick,
        "sim_minutes": tick * 10,
        "wind": {
            "wind_from_deg": round(wind_dir_deg, 1),
            "wind_speed_ms": round(wind_speed_ms, 1),
            "wind_shifted": wind_shifted,
        },
        "deltas": cmp_data["deltas"],
        "optimized": cmp_data["optimized"],
        "baseline": cmp_data["baseline"],
        "wui_highest_alert": wui_status.get("highest_alert", "SAFE"),
        "wui_zones": wui_status.get("zones", []),
        "fleet_count": len(fleet),
    })

    ai_summary = generate_tactical_response(system_prompt, user_context, timeout=6.0)
    engine = "adaption_ai" if ai_summary else "offline_fallback"
    executive_summary = ai_summary if ai_summary else offline_md

    return {
        "title": "FIRELINE TWIN — Mission Benchmark Report",
        "scenario": scenario,
        "tick": tick,
        "engine": engine,
        "executive_summary": executive_summary,
        "wind": {
            "wind_from_deg": wind_dir_deg,
            "wind_speed_ms": wind_speed_ms,
            "wind_shifted": wind_shifted,
        },
        "comparison": cmp_data,
        "wui": wui_status,
        "fleet": fleet,
    }

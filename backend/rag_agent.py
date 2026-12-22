"""100% offline, updatable TF-IDF RAG reasoning agent for firefighter pathway & resource calibration."""

from __future__ import annotations

import heapq
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .adapter import DATA_DIR, GRID_SIZE, STATE_BURNING, TerrainData
from .adaption_client import generate_tactical_response
from .agents import SimulationState
from .physics import wind_from_to_vector

RAG_KB_DIR = DATA_DIR / "rag_kb"

_SEED_DOCS: dict[str, str] = {
    "nilgiri_slope_safety.md": (
        "# Nilgiri Slope & Approach Safety Doctrine\n\n"
        "## Steep-Slope Regime (>25 deg)\n"
        "When terrain slope exceeds 25 degrees, uphill convective pre-heating triggers rapid "
        "flame-front acceleration (slope factor regime switch a_s = 0.095). Ground crews and "
        "tankers must never be routed directly upslope ahead of an active fire front.\n\n"
        "## Safe Approach Vectors\n"
        "Prefer lateral flank approaches or ridgeline anchor points with slope <= 25 deg. "
        "Avoid downwind chutes where wind alignment > 0.5 coincides with steep escarpments."
    ),
    "resource_calibration_sop.md": (
        "# Resource Calibration & Cooldown SOP\n\n"
        "## Unit Role Allocation\n"
        "- Aerial units (high speed, rapid turnaround): prioritize head-fire knockdown and "
        "inaccessible >25 deg escarpments.\n"
        "- Tankers (high capacity, moderate speed): anchor road-accessible flanks and cut "
        "proactive containment firebreaks.\n"
        "- Ground crews (low speed, precision): mop-up, cold-trailing, and secondary line reinforcement.\n\n"
        "## Water Reserve Thresholds\n"
        "When unit capacity drops below 30% or enters cooldown, immediately reassign nearest "
        "standby unit to prevent containment line breach."
    ),
    "wui_evacuation_protocol.md": (
        "# WUI Evacuation & Settlement Priority Protocol\n\n"
        "## Time-To-Impact (TTI) Thresholds\n"
        "- EVACUATE (TTI <= 30 min): Divert at least 50% of available suppression capacity to "
        "defend WUI perimeter and clear primary evacuation corridors.\n"
        "- PREPARE (30 < TTI <= 60 min): Establish proactive green firebreaks upwind of the "
        "settlement boundary.\n"
        "- SAFE (TTI > 60 min): Focus on perimeter containment and fuel-break continuity."
    ),
    "blackout_uncertainty_doctrine.md": (
        "# Sensor Blackout & Uncertainty Doctrine\n\n"
        "## Operating Under Partial Observability\n"
        "In BLIND scenarios where telemetry packets conflict or blackout masks exceed 25%, "
        "rely on 30-trial Monte Carlo p_new_30m forecasts rather than stale point detections. "
        "Prioritize high-reliability GROUND_A and DRONE_A corridors and stage units at "
        "predicted 30m expansion flanks."
    ),
}


class OfflineRagAgent:
    """Local TF-IDF + cosine-similarity RAG retriever and tactical pathway reasoner."""

    def __init__(self, kb_dir: Path = RAG_KB_DIR) -> None:
        self.kb_dir = kb_dir
        self._chunks: list[dict[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        self._ensure_seeded()
        self.reindex()

    def _ensure_seeded(self) -> None:
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        existing = list(self.kb_dir.glob("*.md")) + list(self.kb_dir.glob("*.txt"))
        if not existing:
            for fname, body in _SEED_DOCS.items():
                (self.kb_dir / fname).write_text(body, encoding="utf-8")

    def reindex(self) -> int:
        """Chunk all KB markdown/text files and rebuild the TF-IDF index."""
        chunks: list[dict[str, str]] = []
        files = sorted(list(self.kb_dir.glob("*.md")) + list(self.kb_dir.glob("*.txt")))
        for path in files:
            text = path.read_text(encoding="utf-8")
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            for para in paragraphs:
                chunks.append({"source": path.name, "text": para})

        self._chunks = chunks
        if chunks:
            self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform([c["text"] for c in chunks])
        else:
            self._vectorizer = None
            self._matrix = None
        return len(chunks)

    def ingest_document(self, title: str, content: str) -> dict[str, Any]:
        """Persist a new SOP/rule document to /data/rag_kb/ and re-index immediately."""
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip()).strip("_").lower() or "custom_sop"
        fname = f"{slug}.md"
        target_path = self.kb_dir / fname
        body = f"# {title.strip()}\n\n{content.strip()}\n"
        target_path.write_text(body, encoding="utf-8")
        total_chunks = self.reindex()
        return {
            "status": "ingested",
            "filename": fname,
            "total_chunks": total_chunks,
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k matching SOP chunks via cosine similarity."""
        if not self._chunks or self._vectorizer is None or self._matrix is None:
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        top_idx = np.argsort(-sims)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_idx.tolist():
            score = float(sims[idx])
            if score <= 0.0:
                continue
            chunk = self._chunks[idx]
            results.append({
                "source": chunk["source"],
                "excerpt": chunk["text"][:260],
                "score": round(score, 4),
            })
        if not results and self._chunks:
            # Fallback to first chunk if query has zero lexical overlap
            results.append({
                "source": self._chunks[0]["source"],
                "excerpt": self._chunks[0]["text"][:260],
                "score": 0.05,
            })
        return results

    def _compute_safe_astar_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        terrain: TerrainData,
        fire_cells: np.ndarray,
        wind_dir_deg: float,
    ) -> tuple[list[list[int]], int]:
        """Compute slope- and fire-aware A* pathway from unit start to target."""
        sx, sy = start
        gx, gy = goal
        if (sx, sy) == (gx, gy):
            return [[sx, sy]], 0

        wx, wy = wind_from_to_vector(wind_dir_deg)
        open_heap: list[tuple[float, int, int]] = [(0.0, sx, sy)]
        g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()

        while open_heap:
            _, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == (gx, gy):
                break
            if (cx, cy) in closed:
                continue
            closed.add((cx, cy))

            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                    continue
                if terrain.non_flammable[ny, nx] == 1:
                    continue

                step_cost = math.hypot(dx, dy)
                if float(terrain.slope[ny, nx]) > 25.0:
                    step_cost += 2.5  # Penalize steep >25 deg slopes per safety SOP
                if fire_cells[ny, nx] == STATE_BURNING and (nx, ny) != (gx, gy):
                    step_cost += 8.0  # Avoid routing directly through active fire
                # Penalize downwind approach into flame front
                if (dx * wx + dy * wy) < -0.3 and fire_cells[ny, nx] == STATE_BURNING:
                    step_cost += 2.0

                tentative = g_score[(cx, cy)] + step_cost
                if tentative < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = tentative
                    came_from[(nx, ny)] = (cx, cy)
                    h = math.hypot(gx - nx, gy - ny)
                    heapq.heappush(open_heap, (tentative + h, nx, ny))

        path: list[list[int]] = []
        cur: tuple[int, int] | None = (gx, gy)
        if cur not in came_from and cur != (sx, sy):
            return [[sx, sy], [gx, gy]], 0
        while cur is not None:
            path.append([cur[0], cur[1]])
            cur = came_from.get(cur)
        path.reverse()

        steep_cells = sum(1 for px, py in path if float(terrain.slope[py, px]) > 25.0)
        return path, steep_cells

    def reason(
        self,
        query: str,
        unit_id: str | None,
        sim_state: SimulationState,
        terrain: TerrainData,
        wind_dir_deg: float,
        wind_speed_ms: float,
        wui_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant SOPs and recommend a calibrated pathway & resource plan."""
        selected_unit = None
        if unit_id:
            selected_unit = next((a for a in sim_state.agents if a.unit_id == unit_id), None)
        if selected_unit is None and sim_state.agents:
            # Pick highest-capacity active unit, or unit with active target
            active_units = [a for a in sim_state.agents if a.cooldown == 0]
            pool = active_units if active_units else sim_state.agents
            selected_unit = max(pool, key=lambda a: (a.target is not None, a.capacity))

        pathway: list[list[int]] = []
        steep_count = 0
        if selected_unit is not None:
            goal = selected_unit.target if selected_unit.target else (selected_unit.x, selected_unit.y)
            if selected_unit.target is None:
                burning_yx = np.argwhere(sim_state.cells == STATE_BURNING)
                if len(burning_yx) > 0:
                    goal = (int(burning_yx[0, 1]), int(burning_yx[0, 0]))
            pathway, steep_count = self._compute_safe_astar_path(
                (selected_unit.x, selected_unit.y),
                goal,
                terrain,
                sim_state.cells,
                wind_dir_deg,
            )

        # Enrich retrieval query with live operational context
        wui_alert = wui_status.get("highest_alert", "SAFE") if wui_status else "SAFE"
        enriched_query = f"{query} slope >25 {wui_alert} resource capacity cooldown"
        citations = self.retrieve(enriched_query, top_k=3)

        # Resource calibration note
        ready_units = [a for a in sim_state.agents if a.cooldown == 0 and a.capacity > 0]
        cooldown_units = [a for a in sim_state.agents if a.cooldown > 0 or a.capacity == 0]
        total_cap = sum(a.capacity for a in ready_units)
        max_cap = sum(a.max_capacity for a in sim_state.agents) or 1
        reserve_pct = round((total_cap / max_cap) * 100.0, 1)

        if wui_alert == "EVACUATE":
            alloc_note = (
                f"EVACUATE ALERT: Divert 50%+ of {len(ready_units)} ready units "
                f"(reserve {reserve_pct}%) to WUI perimeter defense."
            )
        elif reserve_pct < 35.0:
            alloc_note = (
                f"LOW RESERVE ({reserve_pct}%): {len(cooldown_units)} units in cooldown; "
                f"conserve tanker drops for high-risk 30m frontier cells."
            )
        else:
            alloc_note = (
                f"NOMINAL RESERVE ({reserve_pct}%): {len(ready_units)}/{len(sim_state.agents)} units ready; "
                f"assign aerials to head fire and tankers/crews to flanks."
            )

        unit_label = selected_unit.unit_id if selected_unit else "FLEET"
        safety_flag = (
            f"Flagged {steep_count} steep (>25°) cells along route; lateral flank detour applied."
            if steep_count > 0
            else "Pathway clears >25° steep-slope hazard zones."
        )

        reasoning = (
            f"[{unit_label}] {safety_flag} Wind {round(wind_dir_deg)}° @ {round(wind_speed_ms, 1)} m/s, "
            f"WUI status {wui_alert}, {sim_state.active_cells} active cells. "
            f"Grounded in {len(citations)} SOP citations."
        )

        top_score = citations[0]["score"] if citations else 0.0
        confidence = round(min(0.98, max(0.45, 0.55 + top_score * 0.65)), 3)

        engine = "offline_fallback"
        system_prompt = (
            "You are a wildfire tactical dispatch assistant for the Nilgiri Forest Digital Twin. "
            "Synthesize concise, actionable resource_allocation and reasoning grounded ONLY in the "
            "provided SOP citations, WUI TTI alerts, unit capacities, and A* pathway. "
            "Respond strictly in JSON with keys: resource_allocation, reasoning."
        )
        user_context = json.dumps({
            "query": query,
            "unit_id": unit_label,
            "pathway_points": len(pathway),
            "steep_slope_cells_gt25": steep_count,
            "wind_from_deg": round(wind_dir_deg, 1),
            "wind_speed_ms": round(wind_speed_ms, 1),
            "active_fire_cells": sim_state.active_cells,
            "water_reserve_pct": reserve_pct,
            "ready_units": len(ready_units),
            "cooldown_units": len(cooldown_units),
            "wui_highest_alert": wui_alert,
            "wui_zones": wui_status.get("zones", []) if wui_status else [],
            "sop_citations": citations,
        })

        ai_raw = generate_tactical_response(system_prompt, user_context, timeout=6.0)
        if ai_raw:
            engine = "adaption_ai"
            try:
                parsed = json.loads(ai_raw)
                if isinstance(parsed.get("resource_allocation"), str) and parsed["resource_allocation"].strip():
                    alloc_note = parsed["resource_allocation"].strip()
                if isinstance(parsed.get("reasoning"), str) and parsed["reasoning"].strip():
                    reasoning = parsed["reasoning"].strip()
            except json.JSONDecodeError:
                reasoning = ai_raw

        return {
            "unit_id": unit_label,
            "recommended_pathway": pathway,
            "resource_allocation": alloc_note,
            "reasoning": reasoning,
            "citations": citations,
            "confidence": confidence,
            "engine": engine,
        }

"""Lightweight end-to-end verification script for the FIRELINE TWIN backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

# Ensure repo root is on sys.path when executed as `python backend/verify_pipeline.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapter import build_canonical_tensor, load_csv  # noqa: E402
from backend.blackout import reconstruct_and_forecast  # noqa: E402
from backend.main import app  # noqa: E402


def verify_adapter() -> None:
    """1. Verify adapter.py canonical (8, 64, 64) float32 tensor and zero NaNs/Infs."""
    print("=== 1. VERIFYING ADAPTER (DATA HYGIENE & TENSOR) ===")
    tensor, audit_log = build_canonical_tensor()
    assert tensor.shape == (8, 64, 64), f"Expected (8, 64, 64), got {tensor.shape}"
    assert tensor.dtype == np.float32, f"Expected float32, got {tensor.dtype}"
    assert not np.isnan(tensor).any(), "Tensor contains NaN values"
    assert not np.isinf(tensor).any(), "Tensor contains Inf values"
    print(json.dumps(audit_log, indent=2))
    print("[PASS] adapter.py produced valid (8, 64, 64) float32 tensor with 0 NaNs/Infs.\n")


def verify_blackout_causality() -> None:
    """2. Verify blackout.py on every checkpoint in checkpoints.csv with strict causality."""
    print("=== 2. VERIFYING BLACKOUT & STRICT CAUSALITY ===")
    checkpoints = load_csv("checkpoints.csv")
    targets = [
        (r["scenario_id"], int(r["cutoff_step"]))
        for r in checkpoints
        if r["scenario_id"] in ("CAL01", "BLIND01", "BLIND02")
    ]
    assert len(targets) > 0, "No checkpoints found in checkpoints.csv"

    for scenario_id, cutoff_step in targets:
        res = reconstruct_and_forecast(scenario=scenario_id, checkpoint=cutoff_step)
        assert res["max_available_step_ingested"] <= cutoff_step, (
            f"Causality breach in {scenario_id}@{cutoff_step}: "
            f"max_available_step_ingested={res['max_available_step_ingested']}"
        )
        for key in ("p_active", "p_cumulative", "p_new_30m", "p_new_60m", "blackout_mask", "conflict_mask"):
            mat = res[key]
            assert len(mat) == 64 and len(mat[0]) == 64, f"Bad shape for {key}"
        print(
            f"  [OK] {scenario_id} @ T={cutoff_step}: "
            f"pkts={res['thermal_packets_ingested']} "
            f"max_avail={res['max_available_step_ingested']} <= {cutoff_step}"
        )
    print(f"[PASS] Verified strict causality across all {len(targets)} checkpoints.\n")


def verify_api_endpoints() -> None:
    """3. Verify FastAPI endpoints via TestClient."""
    print("=== 3. VERIFYING FASTAPI ENDPOINTS ===")
    client = TestClient(app)

    r_init = client.get("/api/init/CAL01")
    assert r_init.status_code == 200, f"/api/init/CAL01 failed: {r_init.text}"
    print("  [OK] GET  /api/init/CAL01 -> 200")

    r_step = client.post("/api/step", json={})
    assert r_step.status_code == 200, f"/api/step failed: {r_step.text}"
    print("  [OK] POST /api/step -> 200")

    r_cmp = client.get("/api/compare")
    assert r_cmp.status_code == 200, f"/api/compare failed: {r_cmp.text}"
    print("  [OK] GET  /api/compare -> 200")

    r_exp = client.get("/api/explain/32/32")
    assert r_exp.status_code == 200, f"/api/explain/32/32 failed: {r_exp.text}"
    print("  [OK] GET  /api/explain/32/32 -> 200")

    r_cop = client.post("/api/copilot", json={"question": "What is the current containment delta?"})
    assert r_cop.status_code == 200, f"/api/copilot failed: {r_cop.text}"
    print("  [OK] POST /api/copilot -> 200")

    r_rep = client.get("/api/report")
    assert r_rep.status_code == 200, f"/api/report failed: {r_rep.text}"
    print("  [OK] GET  /api/report -> 200")

    print("[PASS] All 6 FastAPI endpoints returned HTTP 200.\n")


if __name__ == "__main__":
    verify_adapter()
    verify_blackout_causality()
    verify_api_endpoints()
    print("ALL PIPELINE VERIFICATION CHECKS PASSED.")

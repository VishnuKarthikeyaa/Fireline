# FIRELINE TWIN — Offline Quickstart

1. Start the FastAPI backend: `python -m uvicorn backend.main:app --reload --port 8000`
2. Start the Vite frontend: `cd frontend; npm install; npm run dev`
3. Open `http://localhost:5173` and select **OFFLINE 3D** (local `OrbitView` terrain, zero API keys required) or **LIVE SATELLITE 3D** (MapLibre + Esri World Imagery).
4. Select a scenario (`CAL01`, `BLIND01`, `BLIND02`), step or play the simulation, draw manual firebreaks, and inspect WUI evacuation TTI or inject a `+90°` wind shift.
5. Run verification and benchmark deliverables: `python backend/verify_pipeline.py` and `python backend/run_evaluation.py`.

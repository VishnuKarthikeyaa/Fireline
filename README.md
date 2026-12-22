# FIRELINE TWIN — Offline Quickstart

1. Start the FastAPI backend: `python -m uvicorn backend.main:app --reload --port 8000`
2. Start the Vite frontend: `cd frontend; npm install; npm run dev`
3. Open `http://localhost:5173` in your browser and ensure **Offline 3D** is selected in the top header bar (works 100% offline with zero API keys).
4. Select a scenario (`CAL01`, `BLIND01`, `BLIND02`), click **PLAY** or **+10m**, and use **Inject Wind Shift (+90°)** to test dynamic re-routing.
5. Run verification & deliverables anytime: `python backend/verify_pipeline.py` and `python backend/run_evaluation.py`.

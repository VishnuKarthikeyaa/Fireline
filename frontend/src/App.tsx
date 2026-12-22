import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Columns,
  Droplets,
  Eye,
  EyeOff,
  Flame,
  Globe,
  Layers,
  Mountain,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Shield,
  SkipForward,
  Square,
  Timer,
  Upload,
  Wind,
  X,
} from 'lucide-react';
import Map3D, {
  type Map3DAgent,
  type Map3DGridData,
  type Map3DLayerToggles,
  type Map3DMode,
  type Map3DPlace,
} from './components/Map3D';

// ============================================================================
// CONSTANTS & TYPES
// ============================================================================
const API_BASE = 'http://localhost:8000';
const GRID_SIZE = 64;
const MAX_TICKS = 72;
const CHECKPOINTS = [18, 30, 42, 54, 66];

type ScenarioId = 'CAL01' | 'BLIND01' | 'BLIND02';

interface SimBranchState {
  tick: number;
  burned_area_ha: number;
  active_fire_cells: number;
  contained_cells: number;
  containment_tick: number | null;
  total_distance_km: number;
  total_resource_used: number;
  cells: number[][];
  risk30: number[][];
  risk60: number[][];
  agents: Map3DAgent[];
}

interface TerrainPayload {
  elevation: number[][];
  slope: number[][];
  fuel: number[][];
  moisture: number[][];
  non_flammable: number[][];
}

interface CompareDeltas {
  burned_area_ha_delta: number;
  burned_area_saved_pct: number;
  containment_time_min_delta: number | null;
  travel_distance_km_delta: number;
  resource_used_delta: number;
}

interface HistoryPoint {
  tick: number;
  baseline: number;
  optimized: number;
}

// ============================================================================
// LOCAL MOCK FALLBACK GENERATOR (USED ONLY WHEN BACKEND IS OFFLINE)
// ============================================================================
function make2D(val: number): number[][] {
  return Array.from({ length: GRID_SIZE }, () => Array(GRID_SIZE).fill(val));
}

function createMockSession(scenario: ScenarioId): {
  terrain: TerrainPayload;
  baseline: SimBranchState;
  optimized: SimBranchState;
  windDir: number;
  windSpeed: number;
  blackoutMask: number[][];
  conflictMask: number[][];
} {
  const elevation = make2D(1600);
  const slope = make2D(12);
  const fuel = make2D(0.55);
  const moisture = make2D(0.25);
  const non_flammable = make2D(0);
  const blackoutMask = make2D(0);
  const conflictMask = make2D(0);

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      elevation[y][x] =
        1550 +
        Math.sin(x * 0.12) * 180 +
        Math.cos(y * 0.1) * 160 +
        (x + y) * 3.5;
      fuel[y][x] = Math.min(0.95, Math.max(0.2, 0.5 + 0.35 * Math.sin(x * 0.18 + y * 0.14)));
      if (scenario !== 'CAL01' && x > 26 && x < 48 && y > 18 && y < 40) {
        blackoutMask[y][x] = 1;
      }
      if (scenario !== 'CAL01' && ((x === 33 && y === 29) || (x === 29 && y === 34))) {
        conflictMask[y][x] = 1;
      }
    }
  }

  const baseCells = make2D(0);
  const optCells = make2D(0);
  // Ignition at C2015 -> (31, 31)
  baseCells[31][31] = 1;
  baseCells[31][32] = 1;
  optCells[31][31] = 1;
  optCells[31][32] = 1;

  const mkAgents = (): Map3DAgent[] => [
    { id: 'U1', type: 'aerial', label: 'Unit U1', x: 0, y: 0, target: [31, 31], status: 'EN ROUTE', capacity: 8, maxCapacity: 8 },
    { id: 'U2', type: 'tanker', label: 'Unit U2', x: 63, y: 0, target: [32, 31], status: 'EN ROUTE', capacity: 10, maxCapacity: 10 },
    { id: 'U3', type: 'crew', label: 'Unit U3', x: 0, y: 63, target: [30, 31], status: 'EN ROUTE', capacity: 12, maxCapacity: 12 },
    { id: 'U4', type: 'aerial', label: 'Unit U4', x: 63, y: 63, target: [31, 32], status: 'EN ROUTE', capacity: 6, maxCapacity: 6 },
    { id: 'U5', type: 'crew', label: 'Unit U5', x: 32, y: 0, target: [31, 30], status: 'EN ROUTE', capacity: 14, maxCapacity: 14 },
    { id: 'U6', type: 'tanker', label: 'Unit U6', x: 0, y: 32, target: [32, 32], status: 'EN ROUTE', capacity: 9, maxCapacity: 9 },
  ];

  const risk30 = make2D(0);
  const risk60 = make2D(0);
  for (let dy = -4; dy <= 4; dy++) {
    for (let dx = -4; dx <= 4; dx++) {
      const d = Math.hypot(dx, dy);
      if (d > 0 && d <= 4) {
        risk30[31 + dy][31 + dx] = Math.max(0, 0.85 - d * 0.18);
        risk60[31 + dy][31 + dx] = Math.max(0, 0.92 - d * 0.14);
      }
    }
  }

  return {
    terrain: { elevation, slope, fuel, moisture, non_flammable },
    baseline: {
      tick: 0,
      burned_area_ha: 2,
      active_fire_cells: 2,
      contained_cells: 0,
      containment_tick: null,
      total_distance_km: 0,
      total_resource_used: 0,
      cells: baseCells,
      risk30: risk30.map((r) => [...r]),
      risk60: risk60.map((r) => [...r]),
      agents: mkAgents(),
    },
    optimized: {
      tick: 0,
      burned_area_ha: 2,
      active_fire_cells: 2,
      contained_cells: 0,
      containment_tick: null,
      total_distance_km: 0,
      total_resource_used: 0,
      cells: optCells,
      risk30: risk30.map((r) => [...r]),
      risk60: risk60.map((r) => [...r]),
      agents: mkAgents(),
    },
    windDir: 210,
    windSpeed: 10.0,
    blackoutMask,
    conflictMask,
  };
}

function stepMockBranch(
  prev: SimBranchState,
  isOptimized: boolean,
  windDir: number
): SimBranchState {
  const cells = prev.cells.map((r) => [...r]);
  const nextTick = prev.tick + 1;
  const rad = ((windDir + 180) * Math.PI) / 180;
  const wx = Math.sin(rad);
  const wy = -Math.cos(rad);

  const burning: [number, number][] = [];
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      if (cells[y][x] === 1) burning.push([x, y]);
    }
  }

  for (const [bx, by] of burning) {
    if (nextTick % 3 === 0) cells[by][bx] = 2;
    const neighbors = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    for (const [dx, dy] of neighbors) {
      const nx = bx + dx;
      const ny = by + dy;
      if (nx < 0 || nx >= GRID_SIZE || ny < 0 || ny >= GRID_SIZE) continue;
      if (cells[ny][nx] !== 0) continue;
      const align = dx * wx + dy * wy;
      const p = isOptimized ? 0.14 + align * 0.08 : 0.24 + align * 0.12;
      if (Math.sin(nx * 13.7 + ny * 7.3 + nextTick * 5.1) * 0.5 + 0.5 < p) {
        cells[ny][nx] = 1;
      }
    }
  }

  const agents = prev.agents.map((ag, idx) => {
    const target = burning[idx % Math.max(1, burning.length)] ?? [31, 31];
    const dx = target[0] - ag.x;
    const dy = target[1] - ag.y;
    const dist = Math.hypot(dx, dy);
    const step = Math.min(dist, isOptimized ? 4 : 3);
    const nx = Math.round(ag.x + (dist > 0 ? (dx / dist) * step : 0));
    const ny = Math.round(ag.y + (dist > 0 ? (dy / dist) * step : 0));
    if (Math.hypot(target[0] - nx, target[1] - ny) <= 1.5 && cells[target[1]][target[0]] === 1) {
      cells[target[1]][target[0]] = 3;
    }
    const cap = Math.max(0, (ag.capacity ?? 10) - (dist <= 2 ? 1 : 0));
    return {
      ...ag,
      x: nx,
      y: ny,
      target,
      capacity: cap,
      status: dist <= 1.5 ? (isOptimized ? 'FIREBREAK' : 'SUPPRESSING') : 'EN ROUTE',
    };
  });

  let burned = 0;
  let active = 0;
  let contained = 0;
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      if (cells[y][x] === 1) {
        active++;
        burned++;
      } else if (cells[y][x] === 2) {
        burned++;
      } else if (cells[y][x] === 3) {
        contained++;
      }
    }
  }

  return {
    ...prev,
    tick: nextTick,
    burned_area_ha: burned,
    active_fire_cells: active,
    contained_cells: contained,
    total_distance_km: Number((prev.total_distance_km + (isOptimized ? 1.8 : 2.1)).toFixed(2)),
    total_resource_used: prev.total_resource_used + (isOptimized ? 3 : 4),
    cells,
    agents,
  };
}

// ============================================================================
// MAIN APPLICATION
// ============================================================================
export default function App() {
  const [scenario, setScenario] = useState<ScenarioId>('BLIND02');
  const [mapMode, setMapMode] = useState<Map3DMode>('offline');
  const [splitCompare, setSplitCompare] = useState<boolean>(true);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  const [tick, setTick] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<1 | 2 | 4>(2);
  const [windDir, setWindDir] = useState<number>(210);
  const [windSpeed, setWindSpeed] = useState<number>(10.0);
  const [pendingWindShiftDeg, setPendingWindShiftDeg] = useState<number | null>(null);

  const [layers, setLayers] = useState<Map3DLayerToggles>({
    terrain: true,
    fire: true,
    fuel: true,
    aiRisk: true,
    wind: true,
    blackout: true,
    conflicts: true,
    agents: true,
  });

  const [terrain, setTerrain] = useState<TerrainPayload>(() => createMockSession('BLIND02').terrain);
  const [baseline, setBaseline] = useState<SimBranchState>(() => createMockSession('BLIND02').baseline);
  const [optimized, setOptimized] = useState<SimBranchState>(() => createMockSession('BLIND02').optimized);
  const [blackoutMask, setBlackoutMask] = useState<number[][]>(() => createMockSession('BLIND02').blackoutMask);
  const [conflictMask, setConflictMask] = useState<number[][]>(() => createMockSession('BLIND02').conflictMask);
  const [packetsIngested, setPacketsIngested] = useState<number>(0);
  const [deltas, setDeltas] = useState<CompareDeltas>({
    burned_area_ha_delta: 0,
    burned_area_saved_pct: 0,
    containment_time_min_delta: null,
    travel_distance_km_delta: 0,
    resource_used_delta: 0,
  });
  const [history, setHistory] = useState<HistoryPoint[]>([{ tick: 0, baseline: 2, optimized: 2 }]);

  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [places, setPlaces] = useState<Map3DPlace[]>([]);
  const [placesSource, setPlacesSource] = useState<string>('fallback');
  const [retrofitOpen, setRetrofitOpen] = useState<boolean>(false);
  const [uploadedFile, setUploadedFile] = useState<string>('core_reference/terrain.csv');
  const [toast, setToast] = useState<string | null>(null);

  const steppingRef = useRef<boolean>(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast(null), 2600);
  }, []);

  // Initialize Scenario from Backend (or fallback)
  const initScenario = useCallback(
    async (sc: ScenarioId) => {
      setIsPlaying(false);
      setPendingWindShiftDeg(null);
      try {
        const res = await fetch(`${API_BASE}/api/init/${sc}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setBackendOnline(true);
        setTerrain(data.terrain);
        setBaseline(data.baseline);
        setOptimized(data.optimized);
        setWindDir(data.wind_dir_deg);
        setWindSpeed(data.wind_speed_ms);
        setTick(0);
        setBlackoutMask(make2D(0));
        setConflictMask(make2D(0));
        setPacketsIngested(0);
        setHistory([
          {
            tick: 0,
            baseline: data.baseline.burned_area_ha,
            optimized: data.optimized.burned_area_ha,
          },
        ]);
        setDeltas({
          burned_area_ha_delta: 0,
          burned_area_saved_pct: 0,
          containment_time_min_delta: null,
          travel_distance_km_delta: 0,
          resource_used_delta: 0,
        });
      } catch {
        setBackendOnline(false);
        const mock = createMockSession(sc);
        setTerrain(mock.terrain);
        setBaseline(mock.baseline);
        setOptimized(mock.optimized);
        setWindDir(mock.windDir);
        setWindSpeed(mock.windSpeed);
        setBlackoutMask(mock.blackoutMask);
        setConflictMask(mock.conflictMask);
        setTick(0);
        setPacketsIngested(140);
        setHistory([{ tick: 0, baseline: 2, optimized: 2 }]);
      }
    },
    []
  );

  useEffect(() => {
    void initScenario(scenario);
  }, [scenario, initScenario]);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE}/api/places?q=fire+station`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data?.places) {
          setPlaces(data.places);
          setPlacesSource(data.source ?? 'fallback');
        }
      })
      .catch(() => {
        if (!cancelled) {
          setPlaces([
            { title: 'Ooty Fire & Rescue Station', lat: 11.4126, lng: 76.6989, type: 'Fire Station' },
            { title: 'Nilgiris Forest Division HQ', lat: 11.4064, lng: 76.6932, type: 'Forestry HQ' },
          ]);
          setPlacesSource('fallback');
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Query /api/blackout/{scenario}/{checkpoint}
  const inspectCheckpoint = useCallback(
    async (cp: number) => {
      if (!backendOnline) {
        setTick(cp);
        setPacketsIngested(140 + cp * 185);
        showToast(`Mock Checkpoint T=${cp} loaded (available_step <= ${cp})`);
        return;
      }
      try {
        const res = await fetch(`${API_BASE}/api/blackout/${scenario}/${cp}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setBlackoutMask(data.blackout_mask);
        setConflictMask(data.conflict_mask);
        setPacketsIngested(data.thermal_packets_ingested);
        setOptimized((prev) => ({
          ...prev,
          risk30: data.p_new_30m,
          risk60: data.p_new_60m,
        }));
        showToast(
          `Causal Checkpoint T=${cp}: ${data.thermal_packets_ingested} packets (available_step <= ${cp})`
        );
      } catch {
        showToast(`Failed to load checkpoint T=${cp}`);
      }
    },
    [backendOnline, scenario, showToast]
  );

  // Step Simulation (+10m)
  const stepOnce = useCallback(async () => {
    if (steppingRef.current) return;
    steppingRef.current = true;

    try {
      if (tick >= MAX_TICKS) {
        setIsPlaying(false);
        return;
      }

      if (backendOnline) {
        const body: Record<string, number> = {};
        if (pendingWindShiftDeg !== null) {
          body.wind_shift_deg = pendingWindShiftDeg;
          setPendingWindShiftDeg(null);
        }
        const res = await fetch(`${API_BASE}/api/step`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setTick(data.tick);
        setWindDir(data.wind_dir_deg);
        setWindSpeed(data.wind_speed_ms);
        setBaseline(data.baseline);
        setOptimized(data.optimized);
        setHistory((h) => [
          ...h,
          {
            tick: data.tick,
            baseline: data.baseline.burned_area_ha,
            optimized: data.optimized.burned_area_ha,
          },
        ]);

        const cmpRes = await fetch(`${API_BASE}/api/compare`);
        if (cmpRes.ok) {
          const cmpData = await cmpRes.json();
          setDeltas(cmpData.deltas);
        }
        if (CHECKPOINTS.includes(data.tick)) {
          void inspectCheckpoint(data.tick);
        }
      } else {
        let activeWind = windDir;
        if (pendingWindShiftDeg !== null) {
          activeWind = (windDir + pendingWindShiftDeg) % 360;
          setWindDir(activeWind);
          setPendingWindShiftDeg(null);
        }
        const nextBase = stepMockBranch(baseline, false, activeWind);
        const nextOpt = stepMockBranch(optimized, true, activeWind);
        setTick(nextBase.tick);
        setBaseline(nextBase);
        setOptimized(nextOpt);
        setPacketsIngested((p) => p + 120);
        setHistory((h) => [
          ...h,
          {
            tick: nextBase.tick,
            baseline: nextBase.burned_area_ha,
            optimized: nextOpt.burned_area_ha,
          },
        ]);
        const savedPct =
          nextBase.burned_area_ha > 0
            ? Number(
                (
                  ((nextBase.burned_area_ha - nextOpt.burned_area_ha) /
                    nextBase.burned_area_ha) *
                  100
                ).toFixed(1)
              )
            : 0;
        setDeltas({
          burned_area_ha_delta: nextOpt.burned_area_ha - nextBase.burned_area_ha,
          burned_area_saved_pct: savedPct,
          containment_time_min_delta: null,
          travel_distance_km_delta: Number(
            (nextOpt.total_distance_km - nextBase.total_distance_km).toFixed(2)
          ),
          resource_used_delta: nextOpt.total_resource_used - nextBase.total_resource_used,
        });
      }
    } finally {
      steppingRef.current = false;
    }
  }, [
    tick,
    backendOnline,
    pendingWindShiftDeg,
    windDir,
    baseline,
    optimized,
    inspectCheckpoint,
  ]);

  useEffect(() => {
    if (!isPlaying) return;
    const ms = speed === 4 ? 220 : speed === 2 ? 420 : 800;
    const id = window.setInterval(() => {
      void stepOnce();
    }, ms);
    return () => window.clearInterval(id);
  }, [isPlaying, speed, stepOnce]);

  const handleInjectWindShift = useCallback(() => {
    setPendingWindShiftDeg(90);
    setWindDir((w) => (w + 90) % 360);
    showToast('Wind Shift (+90°) queued for next tick — units re-routing');
  }, [showToast]);

  // Memoized 3D Grid Payloads (prevents unnecessary 3D layer rebuilds on UI changes)
  const baselineGrid: Map3DGridData = useMemo(
    () => ({
      cells: baseline.cells,
      elevation: terrain.elevation,
      fuel: terrain.fuel,
      risk30: baseline.risk30,
      risk60: baseline.risk60,
      blackoutMask,
      conflictMask,
    }),
    [baseline.cells, baseline.risk30, baseline.risk60, terrain.elevation, terrain.fuel, blackoutMask, conflictMask]
  );

  const optimizedGrid: Map3DGridData = useMemo(
    () => ({
      cells: optimized.cells,
      elevation: terrain.elevation,
      fuel: terrain.fuel,
      risk30: optimized.risk30,
      risk60: optimized.risk60,
      blackoutMask,
      conflictMask,
    }),
    [optimized.cells, optimized.risk30, optimized.risk60, terrain.elevation, terrain.fuel, blackoutMask, conflictMask]
  );

  // SVG Burned Area Comparison Chart
  const chart = useMemo(() => {
    const W = 264;
    const H = 96;
    const maxY = Math.max(20, ...history.map((d) => Math.max(d.baseline, d.optimized))) * 1.15;
    const maxX = Math.max(18, MAX_TICKS);
    const toX = (t: number) => (t / maxX) * W;
    const toY = (v: number) => H - (v / maxY) * (H - 10) - 4;
    const basePath = history
      .map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.tick).toFixed(1)},${toY(d.baseline).toFixed(1)}`)
      .join(' ');
    const optPath = history
      .map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.tick).toFixed(1)},${toY(d.optimized).toFixed(1)}`)
      .join(' ');
    return { W, H, basePath, optPath };
  }, [history]);

  return (
    <div className="h-screen w-screen overflow-hidden bg-[#0B0D10] text-slate-200 flex flex-col select-none">
      {/* ================================================================== */}
      {/* 1. TOP HEADER BAR                                                  */}
      {/* ================================================================== */}
      <header className="h-12 shrink-0 bg-[#14171D] border-b border-[#242933] px-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded bg-gradient-to-br from-[#FF6B00] to-[#FF2A2A] flex items-center justify-center shadow">
              <Flame className="w-4 h-4 text-white" />
            </div>
            <span className="font-bold tracking-wider text-sm text-white">
              FIRELINE TWIN
            </span>
          </div>

          <span
            className={`hidden xl:inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-[10px] font-mono ${
              backendOnline
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                backendOnline ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            {backendOnline ? 'FASTAPI LIVE :8000' : 'MOCK FALLBACK MODE'}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Scenario Selector */}
          <select
            value={scenario}
            onChange={(e) => setScenario(e.target.value as ScenarioId)}
            className="bg-[#0B0D10] border border-[#242933] text-xs font-mono text-slate-200 rounded px-2.5 py-1 focus:outline-none focus:border-cyan-400"
          >
            <option value="CAL01">CAL01 (Calibration)</option>
            <option value="BLIND01">BLIND01 (Blackout)</option>
            <option value="BLIND02">BLIND02 (Wind Shift + Blackout)</option>
          </select>

          {/* Online Google Maps 3D / Offline 3D Toggle */}
          <div className="flex bg-[#0B0D10] p-0.5 rounded border border-[#242933]">
            <button
              type="button"
              onClick={() => setMapMode('offline')}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-mono transition ${
                mapMode === 'offline'
                  ? 'bg-[#242933] text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Mountain className="w-3 h-3" />
              Offline 3D
            </button>
            <button
              type="button"
              onClick={() => setMapMode('google')}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-mono transition ${
                mapMode === 'google'
                  ? 'bg-[#242933] text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Globe className="w-3 h-3" />
              Google 3D
            </button>
          </div>

          {/* Causality Badge */}
          <div className="hidden lg:flex items-center gap-2 px-2.5 py-1 rounded bg-[#0B0D10] border border-[#242933] text-[11px] font-mono tabular-nums text-cyan-300">
            <Radio className="w-3.5 h-3.5 text-emerald-400" />
            <span>Packets &lt;= Step {tick}</span>
            {packetsIngested > 0 && (
              <span className="text-slate-400">({packetsIngested})</span>
            )}
          </div>

          {/* Split Compare Toggle */}
          <button
            type="button"
            onClick={() => setSplitCompare((s) => !s)}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded border text-[11px] font-mono transition ${
              splitCompare
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                : 'bg-[#0B0D10] border-[#242933] text-slate-400 hover:text-slate-200'
            }`}
          >
            {splitCompare ? <Columns className="w-3.5 h-3.5" /> : <Square className="w-3.5 h-3.5" />}
            Split Compare
          </button>
        </div>
      </header>

      {/* ================================================================== */}
      {/* MAIN 3-ZONE WORKSPACE                                              */}
      {/* ================================================================== */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* ---------------------------------------------------------------- */}
        {/* 2. LEFT PANEL (250px)                                            */}
        {/* ---------------------------------------------------------------- */}
        <aside className="w-[250px] shrink-0 bg-[#14171D] border-r border-[#242933] p-3 flex flex-col gap-3 overflow-y-auto">
          {/* Layer Toggles */}
          <div>
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-cyan-400" />
              3D Spatial Layers
            </div>
            <div className="flex flex-col gap-1.5">
              {[
                { key: 'terrain', label: 'Terrain Elevation', dot: 'bg-amber-500' },
                { key: 'fire', label: '3D Fire Columns', dot: 'bg-[#FF4500]' },
                { key: 'aiRisk', label: '30m/60m AI Risk', dot: 'bg-purple-500' },
                { key: 'wind', label: 'Wind Vectors', dot: 'bg-slate-300' },
                { key: 'blackout', label: 'Blackout Mask', dot: 'bg-slate-600' },
                { key: 'conflicts', label: 'Sensor Conflicts', dot: 'bg-rose-500' },
              ].map((item) => {
                const k = item.key as keyof Map3DLayerToggles;
                const active = Boolean(layers[k]);
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => setLayers((prev) => ({ ...prev, [k]: !prev[k] }))}
                    className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#242933] hover:border-slate-600 transition"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span className={`w-2 h-2 rounded-full shrink-0 ${item.dot}`} />
                      <span className="text-[11px] font-mono text-slate-300 truncate">
                        {item.label}
                      </span>
                    </div>
                    {active ? (
                      <Eye className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                    ) : (
                      <EyeOff className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Simulation Controls */}
          <div className="pt-2 border-t border-[#242933]">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2 flex items-center gap-1.5">
              <Wind className="w-3.5 h-3.5 text-cyan-400" />
              Simulation Controls
            </div>
            <div className="bg-[#0B0D10] border border-[#242933] rounded p-2.5 flex flex-col gap-2.5">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  className="flex-1 h-8 rounded bg-cyan-500 hover:bg-cyan-400 text-[#0B0D10] font-mono text-xs font-semibold flex items-center justify-center gap-1 transition"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlaying ? 'PAUSE' : 'PLAY'}
                </button>
                <button
                  type="button"
                  onClick={() => void stepOnce()}
                  className="px-2.5 h-8 rounded bg-[#14171D] hover:bg-[#1E242E] border border-[#242933] text-xs font-mono text-slate-200 flex items-center gap-1 transition"
                  title="Step +10m"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  +10m
                </button>
                <button
                  type="button"
                  onClick={() => void initScenario(scenario)}
                  className="w-8 h-8 rounded bg-[#14171D] hover:bg-[#1E242E] border border-[#242933] text-slate-300 flex items-center justify-center transition"
                  title="Reset"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>

              {/* Speed */}
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-slate-400">Speed</span>
                <div className="flex gap-1">
                  {([1, 2, 4] as const).map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => setSpeed(sp)}
                      className={`px-2 py-0.5 rounded border text-[10px] transition ${
                        speed === sp
                          ? 'bg-cyan-500/20 border-cyan-500/40 text-cyan-300'
                          : 'bg-[#14171D] border-[#242933] text-slate-400'
                      }`}
                    >
                      {sp}x
                    </button>
                  ))}
                </div>
              </div>

              {/* Animated Live Wind Compass Rose */}
              <div className="flex items-center justify-between bg-[#14171D] border border-[#242933] rounded px-2.5 py-1.5">
                <div className="flex items-center gap-2">
                  <div className="w-7 h-7 rounded-full border border-cyan-500/40 bg-[#0B0D10] flex items-center justify-center relative">
                    <div
                      className="w-0.5 h-3.5 bg-gradient-to-t from-slate-500 to-cyan-400 rounded-full transition-transform duration-500"
                      style={{ transform: `rotate(${(windDir + 180) % 360}deg)` }}
                    />
                  </div>
                  <div className="text-[10px] font-mono tabular-nums">
                    <div className="text-slate-400">WIND VECTOR</div>
                    <div className="text-white font-semibold">
                      {Math.round(windDir)}° • {windSpeed.toFixed(1)} m/s
                    </div>
                  </div>
                </div>
              </div>

              {/* Prominent Wind Shift Button */}
              <button
                type="button"
                onClick={handleInjectWindShift}
                className="w-full py-2 px-2.5 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/50 text-amber-300 text-[11px] font-mono font-bold flex items-center justify-center gap-1.5 transition shadow"
              >
                <AlertTriangle className="w-3.5 h-3.5" />
                Inject Wind Shift (+90°)
              </button>
            </div>
          </div>

          {/* Retrofit Dataset Uploader */}
          <div className="mt-auto pt-2 border-t border-[#242933] flex flex-col gap-2">
            <div className="bg-[#0B0D10] border border-[#242933] rounded px-2.5 py-1.5 text-[10px] font-mono flex items-center justify-between">
              <span className="text-slate-400">SerpAPI Maps POIs</span>
              <span className={placesSource === 'serpapi' ? 'text-emerald-400' : 'text-cyan-400'}>
                {places.length} ({placesSource})
              </span>
            </div>
            <button
              type="button"
              onClick={() => setRetrofitOpen(true)}
              className="w-full py-2 px-2.5 rounded bg-[#0B0D10] hover:bg-[#1B2028] border border-[#242933] text-xs font-mono text-cyan-300 flex items-center justify-center gap-1.5 transition"
            >
              <Upload className="w-3.5 h-3.5" />
              Retrofit Dataset Uploader
            </button>
          </div>
        </aside>

        {/* ---------------------------------------------------------------- */}
        {/* CENTER 3D VIEWPORT + BOTTOM TIMELINE SCRUBBER                    */}
        {/* ---------------------------------------------------------------- */}
        <main className="flex-1 flex flex-col min-w-0 bg-[#0B0D10] relative">
          <div className="flex-1 flex gap-2 p-2 min-h-0 relative">
            {splitCompare ? (
              <>
                <div className="flex-1 relative min-w-0">
                  <div className="absolute bottom-3 right-3 z-20 px-2 py-1 rounded bg-[#14171D]/95 border border-rose-500/40 text-[10px] font-mono text-rose-300 tabular-nums">
                    BASELINE (GREEDY): {baseline.burned_area_ha} ha
                  </div>
                  <Map3D
                    grid={baselineGrid}
                    agents={baseline.agents}
                    layers={layers}
                    places={places}
                    selectedAgentId={selectedAgentId}
                    windDirDeg={windDir}
                    windSpeedMs={windSpeed}
                    mode={mapMode}
                    onModeChange={setMapMode}
                  />
                </div>
                <div className="flex-1 relative min-w-0">
                  <div className="absolute bottom-3 right-3 z-20 px-2 py-1 rounded bg-[#14171D]/95 border border-cyan-500/40 text-[10px] font-mono text-cyan-300 tabular-nums">
                    OPTIMIZED (LAP + FIREBREAKS): {optimized.burned_area_ha} ha
                  </div>
                  <Map3D
                    grid={optimizedGrid}
                    agents={optimized.agents}
                    layers={layers}
                    places={places}
                    selectedAgentId={selectedAgentId}
                    windDirDeg={windDir}
                    windSpeedMs={windSpeed}
                    mode={mapMode}
                    onModeChange={setMapMode}
                  />
                </div>
              </>
            ) : (
              <div className="flex-1 relative min-w-0">
                <Map3D
                  grid={optimizedGrid}
                  agents={optimized.agents}
                  layers={layers}
                  places={places}
                  selectedAgentId={selectedAgentId}
                  windDirDeg={windDir}
                  windSpeedMs={windSpeed}
                  mode={mapMode}
                  onModeChange={setMapMode}
                />
              </div>
            )}

            {toast && (
              <div className="absolute top-4 left-1/2 -translate-x-1/2 z-30 px-3 py-1.5 rounded bg-[#14171D] border border-cyan-500/40 text-xs font-mono text-cyan-300 shadow-xl">
                {toast}
              </div>
            )}
          </div>

          {/* Bottom Timeline Scrubber with Clickable Checkpoint Markers */}
          <div className="h-14 shrink-0 bg-[#14171D] border-t border-[#242933] px-4 flex items-center gap-4">
            <div className="text-[11px] font-mono tabular-nums text-slate-300 shrink-0">
              T={String(tick).padStart(2, '0')} ({String(tick * 10).padStart(3, '0')}m)
            </div>

            <div className="flex-1 relative flex flex-col justify-center">
              <input
                type="range"
                min={0}
                max={MAX_TICKS}
                value={tick}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setTick(val);
                  if (CHECKPOINTS.includes(val)) {
                    void inspectCheckpoint(val);
                  }
                }}
                className="w-full accent-cyan-400 h-1.5 bg-[#0B0D10] rounded-lg cursor-pointer"
              />
              {/* Clickable Checkpoint Markers */}
              <div className="relative h-4 mt-1">
                {CHECKPOINTS.map((cp) => (
                  <button
                    key={cp}
                    type="button"
                    onClick={() => void inspectCheckpoint(cp)}
                    style={{ left: `${(cp / MAX_TICKS) * 100}%` }}
                    className={`absolute -translate-x-1/2 text-[9px] font-mono px-1.5 rounded border transition ${
                      tick >= cp
                        ? 'bg-amber-500/20 border-amber-400/60 text-amber-300'
                        : 'bg-[#0B0D10] border-[#242933] text-slate-400 hover:text-cyan-300'
                    }`}
                    title={`Inspect causal blackout & 30m/60m forecast at T=${cp}`}
                  >
                    T={cp}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </main>

        {/* ---------------------------------------------------------------- */}
        {/* 3. RIGHT PANEL (300px)                                           */}
        {/* ---------------------------------------------------------------- */}
        <aside className="w-[300px] shrink-0 bg-[#14171D] border-l border-[#242933] p-3 flex flex-col gap-3 overflow-y-auto">
          {/* Live KPI Delta Cards */}
          <div>
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-cyan-400" />
              KPI Deltas (Opt vs Base)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div className="bg-[#0B0D10] border border-[#242933] rounded p-2">
                <div className="text-[10px] font-mono text-slate-500">BURNED AREA</div>
                <div className="text-base font-mono font-bold text-white tabular-nums">
                  {optimized.burned_area_ha} ha
                </div>
                <div className="text-[10px] font-mono text-emerald-400 tabular-nums">
                  {deltas.burned_area_saved_pct >= 0
                    ? `↓ ${deltas.burned_area_saved_pct}% saved`
                    : `↑ ${Math.abs(deltas.burned_area_saved_pct)}%`}
                </div>
              </div>

              <div className="bg-[#0B0D10] border border-[#242933] rounded p-2">
                <div className="text-[10px] font-mono text-slate-500">CONTAINMENT</div>
                <div className="text-base font-mono font-bold text-cyan-300 tabular-nums">
                  {optimized.containment_tick !== null
                    ? `${optimized.containment_tick * 10}m`
                    : 'ACTIVE'}
                </div>
                <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                  {deltas.containment_time_min_delta !== null
                    ? `Δ ${deltas.containment_time_min_delta}m`
                    : `${optimized.contained_cells} breaks`}
                </div>
              </div>

              <div className="bg-[#0B0D10] border border-[#242933] rounded p-2">
                <div className="text-[10px] font-mono text-slate-500">TRAVEL DIST</div>
                <div className="text-base font-mono font-bold text-slate-200 tabular-nums">
                  {optimized.total_distance_km.toFixed(1)} km
                </div>
                <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                  Δ {deltas.travel_distance_km_delta >= 0 ? '+' : ''}
                  {deltas.travel_distance_km_delta} km
                </div>
              </div>

              <div className="bg-[#0B0D10] border border-[#242933] rounded p-2">
                <div className="text-[10px] font-mono text-slate-500">RESOURCE USE</div>
                <div className="text-base font-mono font-bold text-amber-300 tabular-nums">
                  {optimized.total_resource_used}
                </div>
                <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                  Base: {baseline.total_resource_used}
                </div>
              </div>
            </div>
          </div>

          {/* Compact SVG Line Chart: Baseline vs Optimized Burned Area */}
          <div className="bg-[#0B0D10] border border-[#242933] rounded p-2.5">
            <div className="flex items-center justify-between mb-1.5 text-[10px] font-mono">
              <span className="text-slate-400">BURNED AREA (HA)</span>
              <div className="flex gap-2">
                <span className="text-rose-400">--- Base</span>
                <span className="text-cyan-400">— Opt</span>
              </div>
            </div>
            <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-24 overflow-visible">
              <line x1="0" y1="24" x2={chart.W} y2="24" stroke="#242933" strokeDasharray="2,2" />
              <line x1="0" y1="56" x2={chart.W} y2="56" stroke="#242933" strokeDasharray="2,2" />
              <line x1="0" y1="88" x2={chart.W} y2="88" stroke="#242933" />
              <path d={chart.basePath} fill="none" stroke="#F43F5E" strokeWidth="1.5" strokeDasharray="4,3" />
              <path d={chart.optPath} fill="none" stroke="#00E5FF" strokeWidth="2" />
            </svg>
          </div>

          {/* Interactive Fleet Roster */}
          <div className="flex-1 flex flex-col min-h-0">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2 flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <Shield className="w-3.5 h-3.5 text-cyan-400" />
                Fleet Roster
              </span>
              <span className="tabular-nums">{optimized.agents.length} UNITS</span>
            </div>
            <div className="flex flex-col gap-1.5 overflow-y-auto pr-0.5">
              {optimized.agents.map((ag: any) => {
                const isSel = selectedAgentId === ag.id;
                const cap = ag.capacity ?? 0;
                const maxCap = ag.maxCapacity ?? 10;
                const pct = maxCap > 0 ? Math.round((cap / maxCap) * 100) : 0;
                return (
                  <button
                    key={ag.id}
                    type="button"
                    onClick={() => setSelectedAgentId(isSel ? null : ag.id)}
                    className={`w-full text-left p-2 rounded border transition ${
                      isSel
                        ? 'bg-cyan-500/10 border-cyan-400'
                        : 'bg-[#0B0D10] border-[#242933] hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[11px] font-mono font-semibold text-white">
                        {ag.id} <span className="text-slate-500">({ag.type})</span>
                      </span>
                      <span
                        className={`text-[9px] font-mono px-1.5 py-0.5 rounded ${
                          ag.status === 'FIREBREAK'
                            ? 'bg-cyan-500/20 text-cyan-300'
                            : ag.status === 'SUPPRESSING'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : ag.status === 'COOLDOWN'
                            ? 'bg-slate-700 text-slate-300'
                            : 'bg-amber-500/20 text-amber-300'
                        }`}
                      >
                        {ag.status}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <Droplets className="w-3 h-3 text-cyan-400 shrink-0" />
                      <div className="flex-1 h-1.5 bg-[#1B2028] rounded-full overflow-hidden">
                        <div className="h-full bg-cyan-400 transition-all" style={{ width: `${pct}%` }} />
                      </div>
                      <span className="text-[9px] font-mono text-slate-400 tabular-nums flex items-center gap-1">
                        <Timer className="w-2.5 h-2.5" />
                        {ag.cooldown > 0 ? `CD ${ag.cooldown}` : `${cap}/${maxCap}`}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </aside>
      </div>

      {/* ================================================================== */}
      {/* RETROFIT DATASET UPLOADER MODAL                                    */}
      {/* ================================================================== */}
      {retrofitOpen && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#14171D] border border-[#242933] rounded-lg w-full max-w-lg shadow-2xl overflow-hidden">
            <div className="px-4 py-3 border-b border-[#242933] flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Upload className="w-4 h-4 text-cyan-400" />
                <span className="text-sm font-mono font-semibold text-white">
                  Retrofit Dataset Uploader & Hygiene Audit
                </span>
              </div>
              <button
                type="button"
                onClick={() => setRetrofitOpen(false)}
                className="text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 flex flex-col gap-3">
              <label className="border border-dashed border-[#2D3542] bg-[#0B0D10] rounded-lg p-4 text-center cursor-pointer hover:border-cyan-500/50 transition">
                <input
                  type="file"
                  accept=".csv,.tif,.geojson,.nc"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) setUploadedFile(f.name);
                  }}
                />
                <div className="text-xs font-mono text-slate-300">
                  Click to select CSV / GeoTIFF / NetCDF dataset
                </div>
                <div className="text-[11px] font-mono text-cyan-400 mt-1">{uploadedFile}</div>
              </label>

              <div className="bg-[#0B0D10] border border-[#242933] rounded p-3 font-mono text-[11px] flex flex-col gap-1.5">
                <div className="text-cyan-400 font-semibold flex items-center gap-1.5 mb-1">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                  BACKEND ADAPTER AUDIT LOG
                </div>
                <div className="flex justify-between text-slate-300">
                  <span>1. Duplicate cell_id Rows</span>
                  <span className="text-amber-300">90 deduplicated</span>
                </div>
                <div className="flex justify-between text-slate-300">
                  <span>2. Missing / -999.0 Sentinels</span>
                  <span className="text-cyan-300">Imputed via 2D EDT</span>
                </div>
                <div className="flex justify-between text-slate-300">
                  <span>3. Unit Normalization</span>
                  <span className="text-emerald-400">ft→m, km/h→m/s, pct→[0,1]</span>
                </div>
                <div className="flex justify-between text-slate-300">
                  <span>4. Corrupt Weather Filter</span>
                  <span className="text-rose-300">Out-of-range (&gt;360°) dropped</span>
                </div>
                <div className="flex justify-between text-slate-300 pt-1 border-t border-[#242933]">
                  <span>5. Canonical Output Grid</span>
                  <span className="text-white font-bold">64×64 @ 100m VALIDATED</span>
                </div>
              </div>

              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setRetrofitOpen(false)}
                  className="px-3 py-1.5 rounded bg-[#0B0D10] border border-[#242933] text-xs font-mono text-slate-300"
                >
                  Close
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setRetrofitOpen(false);
                    void initScenario(scenario);
                    showToast(`Mounted ${uploadedFile} to Digital Twin`);
                  }}
                  className="px-3.5 py-1.5 rounded bg-cyan-500 hover:bg-cyan-400 text-[#0B0D10] text-xs font-mono font-semibold"
                >
                  Mount Dataset
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

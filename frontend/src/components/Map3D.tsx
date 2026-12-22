import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import DeckGL from '@deck.gl/react';
import {
  COORDINATE_SYSTEM,
  LinearInterpolator,
  OrbitView,
  type OrbitViewState,
} from '@deck.gl/core';
import { ArcLayer, ColumnLayer, PathLayer, ScatterplotLayer } from '@deck.gl/layers';
import { GoogleMapsOverlay } from '@deck.gl/google-maps';
import { importLibrary, setOptions } from '@googlemaps/js-api-loader';
import {
  AlertTriangle,
  Compass,
  Crosshair,
  Globe,
  Layers,
  Mountain,
  RotateCw,
  WifiOff,
} from 'lucide-react';

// ============================================================================
// CONSTANTS & TYPES
// ============================================================================
const GRID_SIZE = 64;
const CELL_METERS = 100;
const OOTY_CENTER = { lat: 11.4102, lng: 76.695 };

const STATE_UNBURNED = 0;
const STATE_BURNING = 1;
const STATE_BURNED = 2;
const STATE_FIREBREAK = 3;
const STATE_NONFLAMMABLE = 4;

export type Map3DMode = 'offline' | 'google';
type CameraPreset = 'iso' | 'top' | 'ridge';

export interface Map3DLayerToggles {
  terrain: boolean;
  fire?: boolean;
  fuel: boolean;
  aiRisk: boolean;
  blackout: boolean;
  conflicts?: boolean;
  agents: boolean;
  wind?: boolean;
}

export interface Map3DAgent {
  id: string;
  type: 'aerial' | 'tanker' | 'crew' | string;
  label?: string;
  x: number;
  y: number;
  target: [number, number] | number[] | null;
  status: string;
  capacity?: number;
  maxCapacity?: number;
}

export interface Map3DGridData {
  cells: number[][];
  elevation: number[][];
  fuel?: number[][];
  risk30?: number[][];
  risk60?: number[][];
  blackoutMask?: number[][];
  conflictMask?: number[][];
  burnAge?: number[][];
}

export interface Map3DPlace {
  title: string;
  lat: number;
  lng: number;
  type?: string;
  address?: string;
}

export interface Map3DProps {
  grid: Map3DGridData;
  agents: Map3DAgent[];
  layers: Map3DLayerToggles;
  places?: Map3DPlace[];
  selectedAgentId?: string | null;
  windDirDeg?: number;
  windSpeedMs?: number;
  mode?: Map3DMode;
  initialMode?: Map3DMode;
  onModeChange?: (mode: Map3DMode) => void;
  onCellClick?: (x: number, y: number) => void;
}

interface CellDatum {
  x: number;
  y: number;
  position: [number, number, number];
  rawElev: number;
  elev: number;
  fuel: number;
  state: number;
  age: number;
  risk30: number;
  risk60: number;
  blackout: number;
  conflict: number;
}

function gridToLocalXY(x: number, y: number): [number, number] {
  const half = (GRID_SIZE * CELL_METERS) / 2;
  return [
    (x + 0.5) * CELL_METERS - half,
    -((y + 0.5) * CELL_METERS - half),
  ];
}

function gridToLngLat(x: number, y: number): [number, number] {
  const halfCells = GRID_SIZE / 2;
  const dxMeters = (x + 0.5 - halfCells) * CELL_METERS;
  const dyMeters = -(y + 0.5 - halfCells) * CELL_METERS;
  const latOffset = dyMeters / 111320;
  const lngOffset =
    dxMeters / (111320 * Math.cos((OOTY_CENTER.lat * Math.PI) / 180));
  return [OOTY_CENTER.lng + lngOffset, OOTY_CENTER.lat + latOffset];
}

const CAMERA_PRESETS: Record<CameraPreset, OrbitViewState> = {
  iso: {
    target: [0, 0, 140],
    rotationX: 48,
    rotationOrbit: -35,
    zoom: -3.2,
  },
  top: {
    target: [0, 0, 100],
    rotationX: 88,
    rotationOrbit: 0,
    zoom: -3.35,
  },
  ridge: {
    target: [0, 0, 180],
    rotationX: 24,
    rotationOrbit: -65,
    zoom: -2.85,
  },
};

const ORBIT_TRANSITION = new LinearInterpolator(['target', 'rotationX', 'rotationOrbit', 'zoom']);

// Pre-seeded wind particle grid for 3D streamline animation
const WIND_SEEDS = Array.from({ length: 64 }, (_, i) => ({
  gx: ((i % 8) + 0.5) * 8,
  gy: (Math.floor(i / 8) + 0.5) * 8,
  phaseOffset: (i * 0.137) % 1,
}));

// ============================================================================
// MAP3D COMPONENT
// ============================================================================
export const Map3D: React.FC<Map3DProps> = React.memo(({
  grid,
  agents,
  layers,
  places = [],
  selectedAgentId = null,
  windDirDeg = 0,
  windSpeedMs = 0,
  mode: controlledMode,
  initialMode = 'offline',
  onModeChange,
  onCellClick,
}) => {
  const [internalMode, setInternalMode] = useState<Map3DMode>(initialMode);
  const mode = controlledMode ?? internalMode;
  const setMode = (next: Map3DMode) => {
    setInternalMode(next);
    onModeChange?.(next);
  };

  const [mapsError, setMapsError] = useState<string | null>(null);
  const [animTime, setAnimTime] = useState<number>(0);
  const [autoOrbit, setAutoOrbit] = useState<boolean>(false);
  const [hoveredCell, setHoveredCell] = useState<CellDatum | null>(null);
  const [viewState, setViewState] = useState<OrbitViewState>(CAMERA_PRESETS.iso);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const googleMapRef = useRef<unknown>(null);
  const overlayRef = useRef<GoogleMapsOverlay | null>(null);

  const apiKey = (import.meta.env.VITE_GOOGLE_MAPS_API_KEY as string | undefined)?.trim();

  // 60fps animation clock for fire flicker, wind streamlines, conflict pulse, and auto-orbit
  useEffect(() => {
    let rafId: number;
    let lastTs = performance.now();
    const tick = (ts: number) => {
      const dt = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;
      setAnimTime(ts * 0.001);
      if (autoOrbit && mode === 'offline') {
        setViewState((prev) => ({
          ...prev,
          rotationOrbit: ((prev.rotationOrbit ?? -35) + dt * 9) % 360,
          transitionDuration: 0,
        }));
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [autoOrbit, mode]);

  const applyPreset = useCallback((preset: CameraPreset) => {
    setAutoOrbit(false);
    setViewState({
      ...CAMERA_PRESETS[preset],
      transitionDuration: 700,
      transitionInterpolator: ORBIT_TRANSITION,
    });
  }, []);

  const { cellData, minElev } = useMemo(() => {
    let minE = Infinity;
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const e = grid.elevation?.[y]?.[x] ?? 1600;
        if (e < minE) minE = e;
      }
    }
    if (!Number.isFinite(minE)) minE = 1600;

    const list: CellDatum[] = [];
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const rawElev = grid.elevation?.[y]?.[x] ?? minE;
        const relElev = Math.max(4, (rawElev - minE) * 0.65);
        const pos2D =
          mode === 'offline' ? gridToLocalXY(x, y) : gridToLngLat(x, y);
        list.push({
          x,
          y,
          position: [pos2D[0], pos2D[1], mode === 'offline' ? relElev : 0],
          rawElev,
          elev: relElev,
          fuel: grid.fuel?.[y]?.[x] ?? 0.5,
          state: grid.cells?.[y]?.[x] ?? STATE_UNBURNED,
          age: grid.burnAge?.[y]?.[x] ?? 1,
          risk30: grid.risk30?.[y]?.[x] ?? 0,
          risk60: grid.risk60?.[y]?.[x] ?? 0,
          blackout: grid.blackoutMask?.[y]?.[x] ?? 0,
          conflict: grid.conflictMask?.[y]?.[x] ?? 0,
        });
      }
    }
    return { cellData: list, minElev: minE };
  }, [grid, mode]);

  const deckLayers = useMemo(() => {
    const isOffline = mode === 'offline';
    const coordSys = isOffline
      ? COORDINATE_SYSTEM.CARTESIAN
      : COORDINATE_SYSTEM.LNGLAT;
    const radiusMeters = isOffline ? 46 : 44;

    const burningCells = cellData.filter((c) => c.state === STATE_BURNING);
    const specialCells = cellData.filter(
      (c) => c.state === STATE_BURNED || c.state === STATE_FIREBREAK
    );
    const riskCells = cellData.filter(
      (c) =>
        c.state === STATE_UNBURNED && (c.risk30 > 0.2 || c.risk60 > 0.25)
    );
    const blackoutCells = cellData.filter((c) => c.blackout === 1);
    const conflictCells = cellData.filter((c) => c.conflict === 1);

    const pulsePhase = animTime * 4.0;
    const pulseScale = 0.75 + 0.35 * Math.sin(pulsePhase);

    const result: any[] = [];

    // 1. Base 3D Terrain Grid
    if (isOffline || layers.terrain) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'terrain-grid-3d',
          data: cellData,
          coordinateSystem: coordSys,
          diskResolution: 4,
          angle: 45,
          radius: radiusMeters,
          extruded: true,
          pickable: true,
          getPosition: (d) => [d.position[0], d.position[1], 0],
          getElevation: (d) => (isOffline ? d.elev : 4),
          getFillColor: (d) => {
            if (d.state === STATE_NONFLAMMABLE) return [20, 32, 43, 235];
            const eNorm = Math.min(1, d.elev / 650);
            const f = layers.fuel ? d.fuel : 0.25;
            const r = Math.floor(18 + eNorm * 34 + f * 12);
            const g = Math.floor(24 + eNorm * 30 + f * 52);
            const b = Math.floor(32 + eNorm * 24);
            return [r, g, b, isOffline ? 245 : 110];
          },
          onHover: (info) => {
            setHoveredCell((info.object as CellDatum | undefined) ?? null);
          },
          onClick: (info) => {
            if (info.object && onCellClick) {
              onCellClick(info.object.x, info.object.y);
            }
          },
          updateTriggers: {
            getFillColor: [layers.fuel, layers.terrain, isOffline],
            getElevation: [isOffline],
          },
        })
      );
    }

    // 2. Charred (#2A2E35) & Cyan Firebreak (#00E5FF) Cells
    if (specialCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'charred-firebreak-3d',
          data: specialCells,
          coordinateSystem: coordSys,
          diskResolution: 4,
          angle: 45,
          radius: radiusMeters * 0.96,
          extruded: true,
          pickable: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev : 0,
          ],
          getElevation: (d) => (d.state === STATE_FIREBREAK ? 46 : 12),
          getFillColor: (d) =>
            d.state === STATE_FIREBREAK
              ? [0, 229, 255, 235]
              : [42, 46, 53, 235],
        })
      );
    }

    // 3. Multi-layered Animated 3D Fire Columns
    if ((layers.fire ?? true) && burningCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'fire-columns-outer-3d',
          data: burningCells,
          coordinateSystem: coordSys,
          diskResolution: 6,
          radius: radiusMeters * 0.88,
          extruded: true,
          pickable: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev : 0,
          ],
          getElevation: (d) =>
            115 + d.age * 55 + 28 * Math.sin(pulsePhase + d.x * 0.7 + d.y * 0.5),
          getFillColor: (d) => {
            const t = Math.min(1, (d.age - 1) / 2);
            const g = Math.round(107 - t * 65);
            const b = Math.round(t * 42);
            return [255, g, b, 230];
          },
          updateTriggers: {
            getElevation: [pulsePhase],
          },
        }),
        new ColumnLayer<CellDatum>({
          id: 'fire-columns-core-3d',
          data: burningCells,
          coordinateSystem: coordSys,
          diskResolution: 6,
          radius: radiusMeters * 0.44,
          extruded: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev : 0,
          ],
          getElevation: (d) =>
            145 + d.age * 62 + 34 * Math.cos(pulsePhase * 1.3 + d.x),
          getFillColor: [255, 214, 102, 245],
          updateTriggers: {
            getElevation: [pulsePhase],
          },
        })
      );
    }

    // 4. Translucent Violet 3D Risk Surface (#A855F7)
    if (layers.aiRisk && riskCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'ai-risk-surface-3d',
          data: riskCells,
          coordinateSystem: coordSys,
          diskResolution: 4,
          angle: 45,
          radius: radiusMeters * 0.92,
          extruded: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev + 6 : 6,
          ],
          getElevation: (d) => Math.max(20, d.risk30 * 115 + d.risk60 * 60),
          getFillColor: (d) => {
            const intensity = Math.max(d.risk30, d.risk60 * 0.7);
            return [168, 85, 247, Math.min(185, Math.round(intensity * 190))];
          },
        })
      );
    }

    // 5. Blackout Dimmed Overlay & Pulsing Sensor Conflict Markers
    if (layers.blackout && blackoutCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'blackout-overlay-3d',
          data: blackoutCells,
          coordinateSystem: coordSys,
          diskResolution: 4,
          angle: 45,
          radius: radiusMeters * 0.95,
          extruded: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev + 2 : 2,
          ],
          getElevation: 16,
          getFillColor: [8, 10, 14, 175],
        })
      );
    }

    if ((layers.conflicts ?? layers.blackout) && conflictCells.length > 0) {
      result.push(
        new ScatterplotLayer<CellDatum>({
          id: 'sensor-conflict-pulse',
          data: conflictCells,
          coordinateSystem: coordSys,
          pickable: false,
          stroked: true,
          filled: true,
          getPosition: (d) => [
            d.position[0],
            d.position[1],
            isOffline ? d.elev + 38 : 38,
          ],
          getRadius: 46 * pulseScale,
          getFillColor: [244, 63, 94, 95],
          getLineColor: [244, 63, 94, 240],
          lineWidthMinPixels: 2,
          updateTriggers: {
            getRadius: [pulseScale],
          },
        })
      );
    }

    // 6. Animated 3D Wind Streamlines
    if (layers.wind && isOffline) {
      const towardRad = (((windDirDeg + 180) % 360) * Math.PI) / 180;
      const wx = Math.sin(towardRad);
      const wy = -Math.cos(towardRad);
      const flowSpeed = Math.max(0.18, windSpeedMs * 0.045);

      const streamPaths = WIND_SEEDS.map((s) => {
        const progress = (animTime * flowSpeed + s.phaseOffset) % 1;
        const travel = (progress - 0.5) * 10;
        const x0 = s.gx + wx * travel;
        const y0 = s.gy + wy * travel;
        const x1 = x0 + wx * 3.8;
        const y1 = y0 + wy * 3.8;
        const p0 = gridToLocalXY(x0, y0);
        const p1 = gridToLocalXY(x1, y1);
        const z = 440 + Math.sin(s.phaseOffset * 6.28) * 60;
        return {
          path: [
            [p0[0], p0[1], z],
            [p1[0], p1[1], z],
          ],
          alpha: Math.round(Math.sin(progress * Math.PI) * 170),
        };
      });

      result.push(
        new PathLayer({
          id: 'wind-streamlines-3d',
          data: streamPaths,
          coordinateSystem: COORDINATE_SYSTEM.CARTESIAN,
          getPath: (d: any) => d.path,
          getColor: (d: any) => [148, 226, 255, d.alpha],
          getWidth: 16,
          widthMinPixels: 1.5,
          updateTriggers: {
            getPath: [animTime, windDirDeg, windSpeedMs],
            getColor: [animTime],
          },
        })
      );
    }

    // 7. 3D Firefighting Unit Markers + Selected Unit Beacon + A* Path Arcs
    if (layers.agents && agents.length > 0) {
      const agentData = agents.map((ag) => {
        const ax = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.x)));
        const ay = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.y)));
        const baseElev = isOffline
          ? Math.max(4, ((grid.elevation?.[ay]?.[ax] ?? minElev) - minElev) * 0.65)
          : 0;
        const pos = isOffline ? gridToLocalXY(ag.x, ag.y) : gridToLngLat(ag.x, ag.y);

        let targetPos: [number, number, number] | null = null;
        if (ag.target && ag.target.length >= 2) {
          const tx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.target[0])));
          const ty = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.target[1])));
          const tElev = isOffline
            ? Math.max(4, ((grid.elevation?.[ty]?.[tx] ?? minElev) - minElev) * 0.65)
            : 0;
          const t2d = isOffline ? gridToLocalXY(tx, ty) : gridToLngLat(tx, ty);
          targetPos = [t2d[0], t2d[1], tElev + 30];
        }

        return {
          ...ag,
          pos3D: [pos[0], pos[1], baseElev] as [number, number, number],
          target3D: targetPos,
          isSelected: ag.id === selectedAgentId,
        };
      });

      result.push(
        new ColumnLayer({
          id: 'agent-pillars-3d',
          data: agentData,
          coordinateSystem: coordSys,
          diskResolution: 8,
          radius: 38,
          extruded: true,
          pickable: true,
          getPosition: (d: any) => d.pos3D,
          getElevation: (d: any) => (d.type === 'aerial' ? 250 : 160),
          getFillColor: (d: any) => {
            if (d.status === 'COOLDOWN') return [100, 116, 139, 230];
            if (d.type === 'aerial') return [56, 189, 248, 250];
            if (d.type === 'tanker') return [16, 185, 129, 250];
            return [250, 204, 21, 250];
          },
        })
      );

      const selectedAgents = agentData.filter((d) => d.isSelected);
      if (selectedAgents.length > 0) {
        result.push(
          new ScatterplotLayer({
            id: 'agent-selected-beacon',
            data: selectedAgents,
            coordinateSystem: coordSys,
            stroked: true,
            filled: false,
            getPosition: (d: any) => [d.pos3D[0], d.pos3D[1], d.pos3D[2] + 15],
            getRadius: 95 * pulseScale,
            getLineColor: [0, 229, 255, 240],
            lineWidthMinPixels: 2.5,
            updateTriggers: {
              getRadius: [pulseScale],
            },
          })
        );
      }

      const arcData = agentData.filter((d) => d.target3D !== null);
      if (arcData.length > 0) {
        result.push(
          new ArcLayer({
            id: 'agent-astar-arcs',
            data: arcData,
            coordinateSystem: coordSys,
            getSourcePosition: (d: any) => [
              d.pos3D[0],
              d.pos3D[1],
              d.pos3D[2] + (d.type === 'aerial' ? 250 : 160),
            ],
            getTargetPosition: (d: any) => d.target3D,
            getSourceColor: (d: any) =>
              d.isSelected ? [255, 255, 255, 255] : [0, 229, 255, 220],
            getTargetColor: [255, 107, 0, 230],
            getWidth: (d: any) => (d.isSelected ? 4.5 : 2.5),
            getHeight: 0.45,
          })
        );
      }
    }

    // 8. SerpAPI Google Maps Tactical POIs
    if (places.length > 0) {
      const poiData = places.map((p) => {
        const dxMeters =
          (p.lng - OOTY_CENTER.lng) *
          111320 *
          Math.cos((OOTY_CENTER.lat * Math.PI) / 180);
        const dyMeters = (p.lat - OOTY_CENTER.lat) * 111320;
        const pos = isOffline ? [dxMeters, dyMeters, 180] : [p.lng, p.lat, 40];
        return { ...p, pos };
      });

      result.push(
        new ScatterplotLayer({
          id: 'serpapi-poi-markers',
          data: poiData,
          coordinateSystem: coordSys,
          pickable: true,
          stroked: true,
          filled: true,
          getPosition: (d: any) => d.pos,
          getRadius: isOffline ? 65 : 55,
          getFillColor: [16, 185, 129, 195],
          getLineColor: [255, 255, 255, 235],
          lineWidthMinPixels: 2,
        })
      );
    }

    return result;
  }, [
    cellData,
    agents,
    places,
    layers,
    mode,
    minElev,
    grid.elevation,
    animTime,
    windDirDeg,
    windSpeedMs,
    selectedAgentId,
    onCellClick,
  ]);

  useEffect(() => {
    if (mode !== 'google') {
      if (overlayRef.current) {
        overlayRef.current.setMap(null);
        overlayRef.current = null;
      }
      googleMapRef.current = null;
      return;
    }

    if (!apiKey) {
      setMapsError(
        'Missing VITE_GOOGLE_MAPS_API_KEY in frontend/.env — switch to Offline 3D Terrain Mode.'
      );
      return;
    }

    let cancelled = false;
    setMapsError(null);

    (async () => {
      try {
        setOptions({ key: apiKey, v: 'weekly' });
        const mapsLib = (await importLibrary('maps')) as {
          Map: new (el: HTMLElement, opts: Record<string, unknown>) => unknown;
        };
        if (cancelled || !mapContainerRef.current) return;

        const map = new mapsLib.Map(mapContainerRef.current, {
          center: OOTY_CENTER,
          zoom: 13.5,
          tilt: 50,
          heading: 25,
          mapId: 'DEMO_MAP_ID',
          disableDefaultUI: false,
          gestureHandling: 'greedy',
        });

        const overlay = new GoogleMapsOverlay({ layers: deckLayers });
        overlay.setMap(map as any);

        googleMapRef.current = map;
        overlayRef.current = overlay;
      } catch (err) {
        if (!cancelled) {
          setMapsError(
            err instanceof Error
              ? err.message
              : 'Failed to load Google Maps 3D API.'
          );
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [mode, apiKey]);

  useEffect(() => {
    if (mode === 'google' && overlayRef.current) {
      overlayRef.current.setProps({ layers: deckLayers });
    }
  }, [mode, deckLayers]);

  const offlineView = useMemo(
    () =>
      new OrbitView({
        id: 'orbit-3d',
        orbitAxis: 'Z',
      }),
    []
  );

  return (
    <div className="relative w-full h-full bg-[#0B0D10] border border-[#242933] rounded overflow-hidden select-none">
      {/* Top-Left Mode Switcher + Animated 3D Camera Presets */}
      <div className="absolute top-3 left-3 z-20 flex flex-wrap items-center gap-1.5">
        <div className="flex items-center gap-1 bg-[#14171D]/90 border border-[#242933] rounded p-1 shadow-xl backdrop-blur-md">
          <button
            type="button"
            onClick={() => setMode('offline')}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono transition ${
              mode === 'offline'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Mountain className="w-3.5 h-3.5" />
            OFFLINE 3D
          </button>
          <button
            type="button"
            onClick={() => setMode('google')}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono transition ${
              mode === 'google'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Globe className="w-3.5 h-3.5" />
            GOOGLE 3D
          </button>
        </div>

        {mode === 'offline' && (
          <div className="flex items-center gap-1 bg-[#14171D]/90 border border-[#242933] rounded p-1 shadow-xl backdrop-blur-md">
            {(['iso', 'top', 'ridge'] as const).map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => applyPreset(preset)}
                className="px-2 py-1 rounded text-[10px] font-mono uppercase text-slate-300 hover:bg-[#242933] hover:text-cyan-300 transition"
              >
                {preset}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setAutoOrbit((o) => !o)}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[10px] font-mono uppercase transition ${
                autoOrbit
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Toggle 3D Auto-Orbit"
            >
              <RotateCw className={`w-3 h-3 ${autoOrbit ? 'animate-spin' : ''}`} />
              ORBIT
            </button>
          </div>
        )}
      </div>

      {/* Top-Right Telemetry & Wind Badge */}
      <div className="absolute top-3 right-3 z-20 flex items-center gap-2 bg-[#14171D]/90 border border-[#242933] rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums text-slate-300 shadow-xl backdrop-blur-md">
        <Layers className="w-3.5 h-3.5 text-cyan-400" />
        <span>64×64×100m</span>
        <span className="text-slate-600">|</span>
        <Compass className="w-3.5 h-3.5 text-amber-400" />
        <span>
          {Math.round(windDirDeg)}° @ {windSpeedMs.toFixed(1)} m/s
        </span>
      </div>

      {/* 3D Viewport */}
      {mode === 'offline' ? (
        <DeckGL
          views={offlineView}
          viewState={viewState}
          onViewStateChange={({ viewState: next }) => {
            setViewState(next as OrbitViewState);
          }}
          controller={true}
          layers={deckLayers}
          style={{ width: '100%', height: '100%', background: '#0B0D10' }}
        />
      ) : (
        <div className="relative w-full h-full">
          <div ref={mapContainerRef} className="w-full h-full" />
          {mapsError && (
            <div className="absolute inset-0 z-30 bg-[#0B0D10]/90 flex flex-col items-center justify-center p-6 text-center">
              <div className="bg-[#14171D] border border-[#242933] rounded-lg p-5 max-w-md flex flex-col items-center gap-3 shadow-2xl">
                <div className="w-10 h-10 rounded-full bg-amber-500/15 border border-amber-500/40 flex items-center justify-center">
                  {apiKey ? (
                    <AlertTriangle className="w-5 h-5 text-amber-400" />
                  ) : (
                    <WifiOff className="w-5 h-5 text-cyan-400" />
                  )}
                </div>
                <div className="text-sm font-mono font-semibold text-white">
                  Google Maps 3D Unavailable
                </div>
                <p className="text-xs font-mono text-slate-400 leading-relaxed">
                  {mapsError}
                </p>
                <button
                  type="button"
                  onClick={() => setMode('offline')}
                  className="px-3.5 py-1.5 rounded bg-cyan-500 hover:bg-cyan-400 text-[#0B0D10] text-xs font-mono font-semibold transition"
                >
                  Switch to Offline 3D Terrain Mode
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Floating 3D Cell Inspector HUD on Hover */}
      {hoveredCell && (
        <div className="absolute bottom-12 left-3 z-20 bg-[#14171D]/92 border border-[#2D3542] rounded p-2.5 shadow-2xl w-[225px] pointer-events-none backdrop-blur-md">
          <div className="flex items-center justify-between border-b border-[#242933] pb-1 mb-1.5">
            <span className="text-[11px] font-mono font-bold text-white flex items-center gap-1">
              <Crosshair className="w-3 h-3 text-cyan-400" />
              CELL ({hoveredCell.x}, {hoveredCell.y})
            </span>
            <span
              className={`text-[9px] font-mono px-1.5 py-0.5 rounded ${
                hoveredCell.blackout === 1
                  ? 'bg-slate-800 text-slate-300'
                  : hoveredCell.conflict === 1
                  ? 'bg-rose-500/20 text-rose-300'
                  : 'bg-emerald-500/15 text-emerald-300'
              }`}
            >
              {hoveredCell.blackout === 1
                ? 'BLACKOUT'
                : hoveredCell.conflict === 1
                ? 'CONFLICT'
                : 'NOMINAL'}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[10px] font-mono tabular-nums">
            <div className="flex justify-between">
              <span className="text-slate-500">ELEV</span>
              <span className="text-slate-200">{Math.round(hoveredCell.rawElev)}m</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">FUEL</span>
              <span className="text-emerald-300">{Math.round(hoveredCell.fuel * 100)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">P(30m)</span>
              <span className="text-purple-300">{Math.round(hoveredCell.risk30 * 100)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">P(60m)</span>
              <span className="text-purple-400">{Math.round(hoveredCell.risk60 * 100)}%</span>
            </div>
          </div>
        </div>
      )}

      {/* Bottom-Left Compact 3D Legend */}
      <div className="absolute bottom-3 left-3 z-20 bg-[#14171D]/90 border border-[#242933] rounded px-2.5 py-1.5 flex items-center gap-3 text-[10px] font-mono text-slate-400 backdrop-blur-md">
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#FF6B00]" />
          Fire
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#2A2E35]" />
          Charred
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#00E5FF]" />
          Firebreak
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-sm bg-[#A855F7]" />
          30m/60m Risk
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-rose-500" />
          Conflict
        </span>
      </div>
    </div>
  );
});

export default Map3D;

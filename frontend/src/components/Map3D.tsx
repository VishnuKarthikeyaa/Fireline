import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import DeckGL, { type DeckGLRef } from '@deck.gl/react';
import {
  COORDINATE_SYSTEM,
  type Layer,
  LinearInterpolator,
  OrbitView,
  type OrbitViewState,
} from '@deck.gl/core';
import {
  ArcLayer,
  ColumnLayer,
  PathLayer,
  PointCloudLayer,
  ScatterplotLayer,
  TextLayer,
} from '@deck.gl/layers';
import { MapLibreOverlay } from '@deck.gl/maplibre';
import * as maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import {
  AlertTriangle,
  Compass,
  Crosshair,
  Layers,
  RotateCw,
  X,
} from 'lucide-react';

// ============================================================================
// CONSTANTS & TYPES
// ============================================================================
const GRID_SIZE = 64;
const CELL_METERS = 100;
const MAX_SMOKE_PARTICLES = 400;

export interface NilgiriZone {
  id: 'ooty' | 'mudumalai' | 'coonoor';
  label: string;
  lat: number;
  lng: number;
}

const NILGIRI_ZONES: Record<NilgiriZone['id'], NilgiriZone> = {
  ooty: {
    id: 'ooty',
    label: 'Ooty / Doddabetta Ridge',
    lat: 11.4008,
    lng: 76.7358,
  },
  mudumalai: {
    id: 'mudumalai',
    label: 'Mudumalai Tiger Reserve',
    lat: 11.5623,
    lng: 76.5345,
  },
  coonoor: {
    id: 'coonoor',
    label: "Coonoor / Lamb's Rock",
    lat: 11.353,
    lng: 76.818,
  },
};

const STATE_UNBURNED = 0;
const STATE_BURNING = 1;
const STATE_BURNED = 2;
const STATE_FIREBREAK = 3;
const STATE_NONFLAMMABLE = 4;

export type Map3DMode = 'offline' | 'google' | 'satellite';
type CameraPreset = 'iso' | 'top' | 'ridge';

export interface Map3DLayerToggles {
  terrain: boolean;
  fire?: boolean;
  smoke?: boolean;
  fuel: boolean;
  aiRisk: boolean;
  blackout: boolean;
  conflicts?: boolean;
  agents: boolean;
  wind?: boolean;
  wui?: boolean;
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
  cooldown?: number;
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

export interface WuiZoneStatus {
  zone_id: string;
  name: string;
  x: number;
  y: number;
  population: number;
  nearest_fire_m: number | null;
  tti_min: number | null;
  status: 'SAFE' | 'PREPARE' | 'EVACUATE' | string;
  evac_target: [number, number];
  evac_vector: [number, number];
}

export interface Map3DProps {
  grid: Map3DGridData;
  agents: Map3DAgent[];
  layers: Map3DLayerToggles;
  places?: Map3DPlace[];
  wuiZones?: WuiZoneStatus[];
  recommendedPathway?: [number, number][];
  roleBadge?: { label: string; color: 'red' | 'green' };
  selectedAgentId?: string | null;
  windDirDeg?: number;
  windSpeedMs?: number;
  mode?: Map3DMode;
  initialMode?: Map3DMode;
  viewState?: OrbitViewState;
  onViewStateChange?: (vs: OrbitViewState) => void;
  drawMode?: boolean;
  drawBudget?: number;
  onModeChange?: (mode: Map3DMode) => void;
  onCellClick?: (x: number, y: number) => void;
  onCommitFirebreaks?: (cells: [number, number][]) => void;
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

interface SmokeParticle {
  gx: number;
  gy: number;
  z: number;
  baseZ: number;
  life: number;
  maxLife: number;
}

interface PreviewDatum {
  x: number;
  y: number;
  pos: [number, number, number];
}

interface SmokePointDatum {
  position: [number, number, number];
  color: [number, number, number, number];
}

interface WindStreamDatum {
  path: [[number, number, number], [number, number, number]];
  alpha: number;
}

interface Agent3DDatum extends Map3DAgent {
  pos3D: [number, number, number];
  target3D: [number, number, number] | null;
  isSelected: boolean;
}

interface Wui3DDatum extends WuiZoneStatus {
  pos3D: [number, number, number];
  exit3D: [number, number, number];
  color: [number, number, number, number];
}

interface Poi3DDatum extends Map3DPlace {
  pos: [number, number, number];
}

function gridToLocalXY(x: number, y: number): [number, number] {
  const half = (GRID_SIZE * CELL_METERS) / 2;
  return [
    (x + 0.5) * CELL_METERS - half,
    -((y + 0.5) * CELL_METERS - half),
  ];
}

function gridToLngLat(
  x: number,
  y: number,
  centerLat: number,
  centerLng: number
): [number, number] {
  const lat = centerLat + ((32 - y) * CELL_METERS) / 111320;
  const lng =
    centerLng +
    ((x - 32) * CELL_METERS) /
      (111320 * Math.cos((centerLat * Math.PI) / 180));
  return [lng, lat];
}

function lngLatToGrid(
  lng: number,
  lat: number,
  centerLat: number,
  centerLng: number
): [number, number] {
  const y = Math.round(32 - ((lat - centerLat) * 111320) / CELL_METERS);
  const x = Math.round(
    32 +
      ((lng - centerLng) * 111320 * Math.cos((centerLat * Math.PI) / 180)) /
        CELL_METERS
  );
  return [x, y];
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
  wuiZones = [],
  recommendedPathway = [],
  roleBadge,
  selectedAgentId = null,
  windDirDeg = 0,
  windSpeedMs = 0,
  mode: controlledMode,
  initialMode = 'offline',
  viewState: controlledViewState,
  onViewStateChange,
  drawMode = false,
  drawBudget = 25,
  onModeChange,
  onCellClick,
  onCommitFirebreaks,
}) => {
  const [internalMode, setInternalMode] = useState<Map3DMode>(initialMode);
  const mode = controlledMode ?? internalMode;
  const setMode = (next: Map3DMode) => {
    setInternalMode(next);
    onModeChange?.(next);
  };

  const [mapError, setMapError] = useState<string | null>(null);
  const [animTime, setAnimTime] = useState<number>(0);
  const [autoOrbit, setAutoOrbit] = useState<boolean>(false);
  const [hoveredCell, setHoveredCell] = useState<CellDatum | null>(null);
  const [internalViewState, setInternalViewState] = useState<OrbitViewState>(CAMERA_PRESETS.iso);
  const viewState = controlledViewState ?? internalViewState;
  const setViewState = useCallback(
    (updater: OrbitViewState | ((prev: OrbitViewState) => OrbitViewState)) => {
      const next =
        typeof updater === 'function' ? updater(viewState) : updater;
      setInternalViewState(next);
      onViewStateChange?.(next);
    },
    [viewState, onViewStateChange]
  );
  const [zoneId, setZoneId] = useState<NilgiriZone['id']>('ooty');
  const [drawPreview, setDrawPreview] = useState<[number, number][]>([]);

  const activeZone = NILGIRI_ZONES[zoneId];

  const containerRef = useRef<HTMLDivElement | null>(null);
  const deckRef = useRef<DeckGLRef | null>(null);
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapLibreRef = useRef<maplibregl.Map | null>(null);
  const overlayRef = useRef<MapLibreOverlay | null>(null);

  const [smokeParticles, setSmokeParticles] = useState<SmokeParticle[]>([]);
  const particlesRef = useRef<SmokeParticle[]>([]);
  const isDrawingRef = useRef<boolean>(false);
  const drawSetRef = useRef<Map<string, [number, number]>>(new Map());
  const deckLayersRef = useRef<Layer[]>([]);
  const initialZoneRef = useRef<NilgiriZone>(activeZone);
  useEffect(() => {
    initialZoneRef.current = activeZone;
  }, [activeZone]);

  const { cellData, minElev, burningSources } = useMemo(() => {
    let minE = Infinity;
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const e = grid.elevation?.[y]?.[x] ?? 1600;
        if (e < minE) minE = e;
      }
    }
    if (!Number.isFinite(minE)) minE = 1600;

    const list: CellDatum[] = [];
    const burning: { x: number; y: number; elev: number }[] = [];

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const rawElev = grid.elevation?.[y]?.[x] ?? minE;
        const relElev = Math.max(4, (rawElev - minE) * 0.65);
        const state = grid.cells?.[y]?.[x] ?? STATE_UNBURNED;
        const pos2D =
          mode === 'offline'
            ? gridToLocalXY(x, y)
            : gridToLngLat(x, y, activeZone.lat, activeZone.lng);

        if (state === STATE_BURNING) {
          burning.push({ x, y, elev: mode === 'offline' ? relElev : 0 });
        }

        list.push({
          x,
          y,
          position: [pos2D[0], pos2D[1], mode === 'offline' ? relElev : 0],
          rawElev,
          elev: relElev,
          fuel: grid.fuel?.[y]?.[x] ?? 0.5,
          state,
          age: grid.burnAge?.[y]?.[x] ?? 1,
          risk30: grid.risk30?.[y]?.[x] ?? 0,
          risk60: grid.risk60?.[y]?.[x] ?? 0,
          blackout: grid.blackoutMask?.[y]?.[x] ?? 0,
          conflict: grid.conflictMask?.[y]?.[x] ?? 0,
        });
      }
    }
    return { cellData: list, minElev: minE, burningSources: burning };
  }, [grid, mode, activeZone]);

  // 60fps animation clock + 3D Smoke Plume particle physics (capped at 400 particles)
  useEffect(() => {
    let rafId: number;
    let lastTs = performance.now();

    const tick = (ts: number) => {
      const dt = Math.min(0.08, (ts - lastTs) / 1000);
      lastTs = ts;

      if (layers.smoke ?? true) {
        const towardRad = (((windDirDeg + 180) % 360) * Math.PI) / 180;
        const wx = Math.sin(towardRad);
        const wy = -Math.cos(towardRad);
        const advectCellsPerSec = Math.max(0.25, windSpeedMs * 0.08);

        const nextParticles: SmokeParticle[] = [];
        for (const p of particlesRef.current) {
          const life = p.life + dt;
          if (life < p.maxLife) {
            p.life = life;
            p.gx += wx * advectCellsPerSec * dt + (Math.random() - 0.5) * 0.15 * dt;
            p.gy += wy * advectCellsPerSec * dt + (Math.random() - 0.5) * 0.15 * dt;
            p.z = p.baseZ + 20 + (life / p.maxLife) * 430;
            nextParticles.push(p);
          }
        }

        if (burningSources.length > 0 && nextParticles.length < MAX_SMOKE_PARTICLES) {
          const spawnCount = Math.min(
            12,
            MAX_SMOKE_PARTICLES - nextParticles.length
          );
          for (let i = 0; i < spawnCount; i++) {
            const src =
              burningSources[Math.floor(Math.random() * burningSources.length)];
            nextParticles.push({
              gx: src.x + (Math.random() - 0.5) * 0.5,
              gy: src.y + (Math.random() - 0.5) * 0.5,
              baseZ: src.elev,
              z: src.elev + 20,
              life: 0,
              maxLife: 2.2 + Math.random() * 1.8,
            });
          }
        }
        particlesRef.current = nextParticles;
        setSmokeParticles(nextParticles);
      } else if (particlesRef.current.length > 0) {
        particlesRef.current = [];
        setSmokeParticles([]);
      }

      setAnimTime(ts * 0.001);
      if (autoOrbit && mode === 'offline' && !drawMode) {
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
  }, [autoOrbit, mode, drawMode, layers.smoke, windDirDeg, windSpeedMs, burningSources, setViewState]);

  const applyPreset = useCallback((preset: CameraPreset) => {
    setAutoOrbit(false);
    setViewState({
      ...CAMERA_PRESETS[preset],
      transitionDuration: 700,
      transitionInterpolator: ORBIT_TRANSITION,
    });
  }, [setViewState]);

  // Interactive 3D Firebreak Drawing Pointer Handlers
  const pickGridCell = useCallback(
    (clientX: number, clientY: number): [number, number] | null => {
      if (!containerRef.current) return null;
      const rect = containerRef.current.getBoundingClientRect();
      const px = clientX - rect.left;
      const py = clientY - rect.top;

      if (mode === 'offline') {
        const picked = deckRef.current?.pickObject({
          x: px,
          y: py,
          layerIds: ['terrain-grid-3d'],
        });
        const obj = picked?.object as CellDatum | undefined;
        if (obj) {
          return [obj.x, obj.y];
        }
        return null;
      } else if (mapLibreRef.current) {
        const lngLat = mapLibreRef.current.unproject([px, py]);
        const [gx, gy] = lngLatToGrid(
          lngLat.lng,
          lngLat.lat,
          activeZone.lat,
          activeZone.lng
        );
        if (gx >= 0 && gx < GRID_SIZE && gy >= 0 && gy < GRID_SIZE) {
          return [gx, gy];
        }
      }
      return null;
    },
    [mode, activeZone.lat, activeZone.lng]
  );

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!drawMode) return;
      isDrawingRef.current = true;
      drawSetRef.current.clear();
      const cell = pickGridCell(e.clientX, e.clientY);
      if (cell) {
        drawSetRef.current.set(`${cell[0]},${cell[1]}`, cell);
        setDrawPreview(Array.from(drawSetRef.current.values()));
      }
    },
    [drawMode, pickGridCell]
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!drawMode || !isDrawingRef.current) return;
      if (drawSetRef.current.size >= drawBudget) return;
      const cell = pickGridCell(e.clientX, e.clientY);
      if (cell) {
        const key = `${cell[0]},${cell[1]}`;
        if (!drawSetRef.current.has(key)) {
          drawSetRef.current.set(key, cell);
          setDrawPreview(Array.from(drawSetRef.current.values()));
        }
      }
    },
    [drawMode, drawBudget, pickGridCell]
  );

  const handlePointerUp = useCallback(() => {
    if (!drawMode || !isDrawingRef.current) return;
    isDrawingRef.current = false;
    const cells = Array.from(drawSetRef.current.values());
    drawSetRef.current.clear();
    setDrawPreview([]);
    if (cells.length > 0) {
      onCommitFirebreaks?.(cells);
    }
  }, [drawMode, onCommitFirebreaks]);

  const deckLayers = useMemo(() => {
    const isOffline = mode === 'offline';
    const coordSys = isOffline
      ? COORDINATE_SYSTEM.CARTESIAN
      : COORDINATE_SYSTEM.LNGLAT;
    const radiusMeters = 42;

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

    const result: Layer[] = [];

    // 1. Base 3D Terrain Grid (Slate #1E293B -> #334155 elevation ramp for clear ridge contrast)
    if (isOffline || layers.terrain) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'terrain-grid-3d',
          data: cellData,
          coordinateSystem: coordSys,
          diskResolution: 24,
          radius: radiusMeters,
          extruded: true,
          pickable: true,
          getPosition: (d) => [d.position[0], d.position[1], 0],
          getElevation: (d) => (isOffline ? d.elev : 4),
          getFillColor: (d) => {
            if (d.state === STATE_NONFLAMMABLE) return [15, 23, 42, 235];
            const eNorm = Math.min(1, d.elev / 650);
            const r = Math.round(30 + eNorm * 21);
            const g = Math.round(41 + eNorm * 24);
            const b = Math.round(59 + eNorm * 26);
            return [r, g, b, isOffline ? 240 : 165];
          },
          onHover: (info) => {
            setHoveredCell((info.object as CellDatum | undefined) ?? null);
          },
          onClick: (info) => {
            if (!drawMode && info.object && onCellClick) {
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

    // Charred (#475569) & Green Firebreak (#22C55E) Cells
    if (specialCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'charred-firebreak-3d',
          data: specialCells,
          coordinateSystem: coordSys,
          diskResolution: 24,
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
              ? [34, 197, 94, 235]
              : [71, 85, 105, 220],
        })
      );
    }

    // 2b. Live Firebreak Draw Preview
    if (drawPreview.length > 0) {
      const previewData: PreviewDatum[] = drawPreview.map(([x, y]) => {
        const pos = isOffline
          ? gridToLocalXY(x, y)
          : gridToLngLat(x, y, activeZone.lat, activeZone.lng);
        const relE = isOffline
          ? Math.max(4, ((grid.elevation?.[y]?.[x] ?? minElev) - minElev) * 0.65)
          : 0;
        return { x, y, pos: [pos[0], pos[1], relE] };
      });
      result.push(
        new ColumnLayer<PreviewDatum>({
          id: 'firebreak-preview-3d',
          data: previewData,
          coordinateSystem: coordSys,
          diskResolution: 24,
          radius: radiusMeters * 0.95,
          extruded: true,
          getPosition: (d) => d.pos,
          getElevation: 65,
          getFillColor: [34, 197, 94, 190],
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
          diskResolution: 24,
          radius: radiusMeters * 0.9,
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
          diskResolution: 24,
          radius: radiusMeters * 0.45,
          extruded: true,
          pickable: true,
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

    // 3b. 3D Smoke Plume & Heat Shimmer (PointCloudLayer, max 400 particles)
    if ((layers.smoke ?? true) && smokeParticles.length > 0) {
      const smokePoints: SmokePointDatum[] = smokeParticles.map((p) => {
        const xy = isOffline
          ? gridToLocalXY(p.gx, p.gy)
          : gridToLngLat(p.gx, p.gy, activeZone.lat, activeZone.lng);
        const relZ = p.z - p.baseZ;
        const lifeFrac = Math.min(1, p.life / p.maxLife);
        const alpha = Math.max(15, Math.round((1 - lifeFrac) * 190));
        const color: [number, number, number, number] =
          relZ < 80 ? [255, 168, 45, alpha] : [75, 85, 99, alpha];
        return {
          position: [xy[0], xy[1], p.z],
          color,
        };
      });

      result.push(
        new PointCloudLayer<SmokePointDatum>({
          id: 'smoke-plume-3d',
          data: smokePoints,
          coordinateSystem: coordSys,
          pointSize: 5.5,
          getPosition: (d) => d.position,
          getColor: (d) => d.color,
          getNormal: [0, 0, 1],
        })
      );
    }

    if (layers.aiRisk && riskCells.length > 0) {
      result.push(
        new ColumnLayer<CellDatum>({
          id: 'ai-risk-surface-3d',
          data: riskCells,
          coordinateSystem: coordSys,
          diskResolution: 24,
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
            return [234, 179, 8, Math.min(185, Math.round(intensity * 190))];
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
          diskResolution: 24,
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

      const streamPaths: WindStreamDatum[] = WIND_SEEDS.map((s) => {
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
        new PathLayer<WindStreamDatum>({
          id: 'wind-streamlines-3d',
          data: streamPaths,
          coordinateSystem: COORDINATE_SYSTEM.CARTESIAN,
          getPath: (d) => d.path,
          getColor: (d) => [217, 119, 6, d.alpha],
          getWidth: 16,
          widthMinPixels: 1.5,
          updateTriggers: {
            getPath: [animTime, windDirDeg, windSpeedMs],
            getColor: [animTime],
          },
        })
      );
    }

    if (layers.agents && agents.length > 0) {
      const agentData: Agent3DDatum[] = agents.map((ag) => {
        const ax = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.x)));
        const ay = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.y)));
        const baseElev = isOffline
          ? Math.max(4, ((grid.elevation?.[ay]?.[ax] ?? minElev) - minElev) * 0.65)
          : 0;
        const pos = isOffline
          ? gridToLocalXY(ag.x, ag.y)
          : gridToLngLat(ag.x, ag.y, activeZone.lat, activeZone.lng);

        let targetPos: [number, number, number] | null = null;
        if (ag.target && ag.target.length >= 2) {
          const tx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.target[0])));
          const ty = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(ag.target[1])));
          const tElev = isOffline
            ? Math.max(4, ((grid.elevation?.[ty]?.[tx] ?? minElev) - minElev) * 0.65)
            : 0;
          const t2d = isOffline
            ? gridToLocalXY(tx, ty)
            : gridToLngLat(tx, ty, activeZone.lat, activeZone.lng);
          targetPos = [t2d[0], t2d[1], tElev + 30];
        }

        return {
          ...ag,
          pos3D: [pos[0], pos[1], baseElev],
          target3D: targetPos,
          isSelected: ag.id === selectedAgentId,
        };
      });

      result.push(
        new ColumnLayer<Agent3DDatum>({
          id: 'agent-pillars-3d',
          data: agentData,
          coordinateSystem: coordSys,
          diskResolution: 8,
          radius: 38,
          extruded: true,
          pickable: true,
          getPosition: (d) => d.pos3D,
          getElevation: (d) => (d.type === 'aerial' ? 250 : 160),
          getFillColor: (d) => {
            if (d.status === 'COOLDOWN') return [100, 116, 139, 230];
            if (d.type === 'aerial') return [234, 179, 8, 250];
            if (d.type === 'tanker') return [22, 163, 74, 250];
            return [220, 38, 38, 250];
          },
        })
      );

      const selectedAgents = agentData.filter((d) => d.isSelected);
      if (selectedAgents.length > 0) {
        result.push(
          new ScatterplotLayer<Agent3DDatum>({
            id: 'agent-selected-beacon',
            data: selectedAgents,
            coordinateSystem: coordSys,
            stroked: true,
            filled: false,
            getPosition: (d) => [d.pos3D[0], d.pos3D[1], d.pos3D[2] + 15],
            getRadius: 95 * pulseScale,
            getLineColor: [22, 163, 74, 240],
            lineWidthMinPixels: 2.5,
            updateTriggers: {
              getRadius: [pulseScale],
            },
          })
        );
      }

      const arcData = agentData.filter(
        (d): d is Agent3DDatum & { target3D: [number, number, number] } =>
          d.target3D !== null
      );
      if (arcData.length > 0) {
        result.push(
          new ArcLayer<Agent3DDatum & { target3D: [number, number, number] }>({
            id: 'agent-astar-arcs',
            data: arcData,
            coordinateSystem: coordSys,
            getSourcePosition: (d) => [
              d.pos3D[0],
              d.pos3D[1],
              d.pos3D[2] + (d.type === 'aerial' ? 250 : 160),
            ],
            getTargetPosition: (d) => d.target3D,
            getSourceColor: (d) =>
              d.isSelected ? [15, 23, 42, 255] : [22, 163, 74, 220],
            getTargetColor: [220, 38, 38, 230],
            getWidth: (d) => (d.isSelected ? 4.5 : 2.5),
            getHeight: 0.45,
          })
        );
      }
    }

    if ((layers.wui ?? true) && wuiZones.length > 0) {
      const wuiData: Wui3DDatum[] = wuiZones.map((z) => {
        const zElev = isOffline
          ? Math.max(4, ((grid.elevation?.[z.y]?.[z.x] ?? minElev) - minElev) * 0.65)
          : 0;
        const pos2d = isOffline
          ? gridToLocalXY(z.x, z.y)
          : gridToLngLat(z.x, z.y, activeZone.lat, activeZone.lng);
        const exit2d = isOffline
          ? gridToLocalXY(z.evac_target[0], z.evac_target[1])
          : gridToLngLat(z.evac_target[0], z.evac_target[1], activeZone.lat, activeZone.lng);

        const color: [number, number, number, number] =
          z.status === 'EVACUATE'
            ? [255, 42, 42, 235]
            : z.status === 'PREPARE'
            ? [245, 158, 11, 230]
            : [16, 185, 129, 210];

        return {
          ...z,
          pos3D: [pos2d[0], pos2d[1], zElev],
          exit3D: [exit2d[0], exit2d[1], zElev + 20],
          color,
        };
      });

      result.push(
        new ScatterplotLayer<Wui3DDatum>({
          id: 'wui-pulsing-rings',
          data: wuiData,
          coordinateSystem: coordSys,
          stroked: true,
          filled: true,
          getPosition: (d) => [d.pos3D[0], d.pos3D[1], d.pos3D[2] + 18],
          getRadius: (d) =>
            (d.status === 'EVACUATE' ? 140 : 105) * pulseScale,
          getFillColor: (d) => [d.color[0], d.color[1], d.color[2], 45],
          getLineColor: (d) => d.color,
          lineWidthMinPixels: 2.5,
          updateTriggers: {
            getRadius: [pulseScale],
          },
        }),
        new PathLayer<Wui3DDatum>({
          id: 'wui-evac-corridors',
          data: wuiData,
          coordinateSystem: coordSys,
          getPath: (d) => [
            [d.pos3D[0], d.pos3D[1], d.pos3D[2] + 25],
            d.exit3D,
          ],
          getColor: (d) => d.color,
          getWidth: 24,
          widthMinPixels: 2,
        }),
        new TextLayer<Wui3DDatum>({
          id: 'wui-zone-labels',
          data: wuiData,
          coordinateSystem: coordSys,
          billboard: true,
          characterSet: 'auto',
          getPosition: (d) => [d.pos3D[0], d.pos3D[1], d.pos3D[2] + 140],
          getPixelOffset: (_d, { index }) => [0, -10 - (index % 2) * 14],
          getText: (d) => {
            const shortName = d.name
              .replace('Town ', '')
              .replace(' Road', '')
              .replace('Settlement ', '')
              .replace(' Station', '');
            return `${shortName} - ${d.tti_min !== null ? `${Math.round(d.tti_min)} min` : d.status}`;
          },
          fontFamily: 'Inter, system-ui, sans-serif',
          fontWeight: 600,
          getSize: 11,
          getColor: [255, 255, 255, 245],
          getBackgroundColor: [15, 23, 42, 220],
          background: true,
          backgroundPadding: [6, 3],
        })
      );
    }

    if (places.length > 0) {
      const poiData: Poi3DDatum[] = places.map((p) => {
        const dxMeters =
          (p.lng - activeZone.lng) *
          111320 *
          Math.cos((activeZone.lat * Math.PI) / 180);
        const dyMeters = (p.lat - activeZone.lat) * 111320;
        const pos: [number, number, number] = isOffline
          ? [dxMeters, dyMeters, 180]
          : [p.lng, p.lat, 40];
        return { ...p, pos };
      });

      result.push(
        new ScatterplotLayer<Poi3DDatum>({
          id: 'serpapi-poi-markers',
          data: poiData,
          coordinateSystem: coordSys,
          pickable: true,
          stroked: true,
          filled: true,
          getPosition: (d) => d.pos,
          getRadius: isOffline ? 65 : 55,
          getFillColor: [16, 185, 129, 195],
          getLineColor: [255, 255, 255, 235],
          lineWidthMinPixels: 2,
        })
      );
    }

    if (recommendedPathway.length >= 2) {
      const pathCoords = recommendedPathway.map(([px, py]) => {
        const z = isOffline
          ? Math.max(4, ((grid.elevation?.[py]?.[px] ?? minElev) - minElev) * 0.65) + 45
          : 45;
        const p2d = isOffline
          ? gridToLocalXY(px, py)
          : gridToLngLat(px, py, activeZone.lat, activeZone.lng);
        return [p2d[0], p2d[1], z] as [number, number, number];
      });
      result.push(
        new PathLayer<{ path: [number, number, number][] }>({
          id: 'rag-recommended-pathway-3d',
          data: [{ path: pathCoords }],
          coordinateSystem: coordSys,
          getPath: (d) => d.path,
          getColor: [22, 163, 74, 245],
          getWidth: 36,
          widthMinPixels: 4,
        })
      );
    }

    return result;
  }, [
    cellData,
    agents,
    places,
    wuiZones,
    smokeParticles,
    recommendedPathway,
    layers,
    mode,
    minElev,
    grid.elevation,
    animTime,
    windDirDeg,
    windSpeedMs,
    selectedAgentId,
    drawMode,
    drawPreview,
    onCellClick,
    activeZone.lat,
    activeZone.lng,
  ]);

  useEffect(() => {
    deckLayersRef.current = deckLayers;
  }, [deckLayers]);

  // Initialize MapLibre GL + Esri World Imagery + MapLibreOverlay (Zero API Key)
  useEffect(() => {
    if (mode === 'offline') {
      if (overlayRef.current && mapLibreRef.current) {
        mapLibreRef.current.removeControl(overlayRef.current);
      }
      if (mapLibreRef.current) {
        mapLibreRef.current.remove();
        mapLibreRef.current = null;
      }
      overlayRef.current = null;
      return;
    }

    if (!mapContainerRef.current) return;
    setMapError(null);

    const z = initialZoneRef.current;
    const map = new maplibregl.Map({
      container: mapContainerRef.current,
      center: [z.lng, z.lat],
      zoom: 13.5,
      pitch: 55,
      bearing: 30,
      style: {
        version: 8,
        sources: {
          'esri-world-imagery': {
            type: 'raster',
            tiles: [
              'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            ],
            tileSize: 256,
            maxzoom: 19,
            attribution: 'Esri World Imagery',
          },
        },
        layers: [
          {
            id: 'esri-world-imagery-layer',
            type: 'raster',
            source: 'esri-world-imagery',
          },
        ],
      },
    });

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');

    const overlay = new MapLibreOverlay({
      interleaved: false,
      layers: deckLayersRef.current,
    });
    map.addControl(overlay);

    map.on('error', (ev: { error?: unknown }) => {
      if (ev?.error) {
        setMapError('Satellite tiles unavailable (offline or network blocked). Switch to Offline 3D Terrain.');
      }
    });

    mapLibreRef.current = map;
    overlayRef.current = overlay;

    return () => {
      map.remove();
      mapLibreRef.current = null;
      overlayRef.current = null;
    };
  }, [mode]);

  // Toggle MapLibre dragPan when drawMode changes
  useEffect(() => {
    if (mode !== 'offline' && mapLibreRef.current) {
      if (drawMode) {
        mapLibreRef.current.dragPan.disable();
      } else {
        mapLibreRef.current.dragPan.enable();
      }
    }
  }, [mode, drawMode]);

  useEffect(() => {
    if (mode !== 'offline' && mapLibreRef.current) {
      mapLibreRef.current.flyTo({
        center: [activeZone.lng, activeZone.lat],
        zoom: 13.5,
        pitch: 55,
        bearing: 30,
        essential: true,
      });
    }
  }, [mode, activeZone.lat, activeZone.lng]);

  useEffect(() => {
    if (mode !== 'offline' && overlayRef.current) {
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
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      className={`relative w-full h-full bg-[#0A0A0A] border border-slate-200 rounded-2xl overflow-hidden shadow-sm select-none ${
        drawMode ? 'cursor-crosshair' : ''
      }`}
    >
      {/* Top-Left Unified Frosted-White Map Header */}
      <div className="absolute top-3 left-3 right-3 z-20 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="flex items-center gap-2 bg-white/90 backdrop-blur-md border border-slate-200 rounded-full px-3 py-1 shadow-sm pointer-events-auto whitespace-nowrap">
          {roleBadge && (
            <>
              <span
                className={`inline-flex items-center gap-1.5 text-[11px] font-semibold tracking-tight ${
                  roleBadge.color === 'red' ? 'text-[#DC2626]' : 'text-[#16A34A]'
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full ${
                    roleBadge.color === 'red' ? 'bg-[#DC2626]' : 'bg-[#16A34A]'
                  }`}
                />
                {roleBadge.label}
              </span>
              <span className="text-slate-300">|</span>
            </>
          )}

          <select
            value={zoneId}
            onChange={(e) => setZoneId(e.target.value as NilgiriZone['id'])}
            className="bg-transparent text-xs font-semibold text-slate-900 focus:outline-none cursor-pointer pr-1"
            title="Select Nilgiri Forest Anchor Zone"
          >
            {Object.values(NILGIRI_ZONES).map((z) => (
              <option key={z.id} value={z.id}>
                {z.label}
              </option>
            ))}
          </select>

          {mode === 'offline' && (
            <>
              <span className="text-slate-300 hidden sm:inline">|</span>
              <div className="hidden sm:flex items-center gap-1">
                {(['iso', 'top', 'ridge'] as const).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    className="px-2 py-0.5 rounded-full text-[10px] font-medium uppercase text-slate-600 hover:bg-slate-100 hover:text-slate-900 transition-colors"
                  >
                    {preset}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setAutoOrbit((o) => !o)}
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium uppercase transition-colors ${
                    autoOrbit
                      ? 'bg-[#111827] text-white'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                  title="Toggle 3D Auto-Orbit"
                >
                  <RotateCw className="w-3 h-3" strokeWidth={1.75} />
                  ORBIT
                </button>
              </div>
            </>
          )}
        </div>

        <div className="flex items-center gap-2 bg-white/90 backdrop-blur-md border border-slate-200 rounded-full px-3 py-1 text-[11px] font-medium tabular-nums text-slate-700 shadow-sm pointer-events-auto whitespace-nowrap">
          <Layers className="w-3.5 h-3.5 text-[#16A34A]" strokeWidth={1.75} />
          <span>64×64×100m</span>
          <span className="text-slate-300">|</span>
          <Compass className="w-3.5 h-3.5 text-[#D97706]" strokeWidth={1.75} />
          <span>
            {Math.round(windDirDeg)}° @ {windSpeedMs.toFixed(1)} m/s
          </span>
        </div>
      </div>

      {drawMode && (
        <div className="absolute top-14 left-3 z-20 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-300 text-[11px] font-medium text-emerald-700 shadow-sm">
          Draw Firebreak Active • Drag on terrain
        </div>
      )}

      {/* 3D Viewport */}
      {mode === 'offline' ? (
        <DeckGL
          ref={deckRef}
          views={offlineView}
          viewState={viewState}
          onViewStateChange={({ viewState: next }) => {
            setViewState(next as OrbitViewState);
          }}
          controller={!drawMode}
          layers={deckLayers}
          style={{ width: '100%', height: '100%', background: '#0F172A' }}
        />
      ) : (
        <div className="relative w-full h-full">
          <div ref={mapContainerRef} className="w-full h-full" />
          {mapError && (
            <div className="absolute inset-0 z-30 bg-white/90 backdrop-blur-sm flex flex-col items-center justify-center p-6 text-center">
              <div className="bg-white border border-slate-200 rounded-xl p-5 max-w-md flex flex-col items-center gap-3 shadow-sm">
                <div className="w-10 h-10 rounded-full bg-amber-50 border border-amber-200 flex items-center justify-center">
                  <AlertTriangle className="w-5 h-5 text-[#D97706]" strokeWidth={1.75} />
                </div>
                <div className="text-sm font-semibold tracking-tight text-slate-900">
                  Satellite Imagery Offline
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">
                  {mapError}
                </p>
                <button
                  type="button"
                  onClick={() => setMode('offline')}
                  className="px-4 py-1.5 rounded-full bg-[#111827] hover:bg-slate-800 text-white text-xs font-medium transition-colors"
                >
                  Switch to Offline 3D Terrain
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Floating 3D Cell Inspector HUD on Hover */}
      {hoveredCell && (
        <div className="absolute bottom-14 left-3 z-20 bg-white/95 backdrop-blur-md border border-slate-200 rounded-xl p-2.5 max-w-[230px] shadow-sm text-slate-900">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-1.5 mb-2">
            <span className="text-[11px] font-semibold tracking-tight text-slate-900 flex items-center gap-1 whitespace-nowrap">
              <Crosshair className="w-3 h-3 text-[#16A34A]" strokeWidth={1.75} />
              CELL ({hoveredCell.x}, {hoveredCell.y})
            </span>
            <div className="flex items-center gap-1">
              <span
                className={`text-[9px] px-1.5 py-0.5 rounded-full font-medium ${
                  hoveredCell.blackout === 1
                    ? 'bg-slate-100 text-slate-700'
                    : hoveredCell.conflict === 1
                    ? 'bg-red-50 text-red-700'
                    : 'bg-emerald-50 text-emerald-700'
                }`}
              >
                {hoveredCell.blackout === 1
                  ? 'BLACKOUT'
                  : hoveredCell.conflict === 1
                  ? 'CONFLICT'
                  : 'NOMINAL'}
              </span>
              <button
                type="button"
                onClick={() => setHoveredCell(null)}
                className="w-4 h-4 rounded-full hover:bg-slate-100 flex items-center justify-center text-slate-400 hover:text-slate-700"
                title="Close Inspector"
              >
                <X className="w-3 h-3" strokeWidth={1.75} />
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-x-5 gap-y-1 text-[11px] font-medium tabular-nums">
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">ELEV</span>
              <span className="text-slate-900">{Math.round(hoveredCell.rawElev)}m</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">FUEL</span>
              <span className="text-[#16A34A]">{Math.round(hoveredCell.fuel * 100)}%</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">P(30m)</span>
              <span className="text-[#D97706]">{Math.round(hoveredCell.risk30 * 100)}%</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">P(60m)</span>
              <span className="text-[#DC2626]">{Math.round(hoveredCell.risk60 * 100)}%</span>
            </div>
          </div>
        </div>
      )}

      {/* Bottom-Left Compact Frosted-White Legend */}
      <div className="absolute bottom-3 left-3 z-20 bg-white/90 backdrop-blur-md border border-slate-200 rounded-full px-3 py-1 flex flex-wrap items-center justify-center gap-x-2.5 gap-y-1 max-w-[calc(100%-16px)] text-[11px] font-medium text-slate-700 shadow-sm">
        <span className="flex items-center gap-1 whitespace-nowrap">
          <span className="w-2 h-2 rounded-full bg-[#FF6B00]" />
          Fire
        </span>
        <span className="flex items-center gap-1 whitespace-nowrap">
          <span className="w-2 h-2 rounded-full bg-[#475569]" />
          Charred
        </span>
        <span className="flex items-center gap-1 whitespace-nowrap">
          <span className="w-2 h-2 rounded-full bg-[#22C55E]" />
          Firebreak
        </span>
        <span className="flex items-center gap-1 whitespace-nowrap">
          <span className="w-2 h-2 rounded-full bg-[#EAB308]" />
          30m/60m Risk
        </span>
        <span className="flex items-center gap-1 whitespace-nowrap">
          <span className="w-2 h-2 rounded-full bg-[#DC2626]" />
          Conflict
        </span>
      </div>
    </div>
  );
});

export default Map3D;

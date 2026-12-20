export type Horizon = 15 | 30 | 60
export type Model = 'persistence' | 'historical_average' | 'xgboost' | 'gru' | 'dcrnn'
export type Policy = 'finite_nonzero_targets' | 'all_finite_targets_including_zeros'

interface Bounds {
  start: string
  end: string
}

export interface Metadata {
  sensor_ids: string[]
  models: Record<Model, string>
  horizon_minutes: Horizon[]
  cadence_minutes: 5
  speed_unit: 'mph'
  forecast_origins: Bounds
  observations: Bounds
}

export interface Observation {
  timestamp: string
  sensor_id: string
  speed_mph: number | null
}

export interface SensorLocation {
  sensor_id: string
  latitude: number
  longitude: number
}

export interface SpatialMetadata {
  sensors: SensorLocation[]
  bounds: { south: number; west: number; north: number; east: number }
  provenance: {
    roads: { feature_count: number; vertex_count: number; geometry_bounds: [number, number, number, number];
      attribution: string; copyright_url: string; sha256: string }
  }
}

export interface HighwayGeometry {
  type: 'FeatureCollection'
  attribution: string
  license: string
  features: {
    type: 'Feature'
    properties: { osm_id: number; highway: string }
    geometry: { type: 'LineString'; coordinates: [number, number][] }
  }[]
}

export interface Forecast {
  sensor_id: string
  model: Model
  horizon_minutes: Horizon
  origin_timestamp: string
  target_timestamp: string
  prediction_mph: number | null
  actual_mph: number | null
  primary_nonzero_mask: boolean
  finite_including_zero_mask: boolean
}

export interface SensorPrediction {
  sensor_id: string
  prediction_mph: number | null
}

export interface NetworkForecast {
  model: Model
  horizon_minutes: Horizon
  origin_timestamp: string
  target_timestamp: string
  forecasts: SensorPrediction[]
}

export interface Metric {
  model: Model
  model_label: string
  horizon_minutes: Horizon
  mask_policy: Policy
  mae_mph: number | null
  rmse_mph: number | null
  eligible_count: number
  excluded_count: number
}

export interface GraphEdge { source: string; target: string; weight: number }
export interface SensorGraph {
  sensor_ids: string[]
  adjacency_sha256: string
  edge_count: number
  non_self_edge_count: number
  self_loop_count: number
  density_including_self: number
  density_excluding_self: number
  zero_non_self_in_degree: number
  zero_non_self_out_degree: number
  edges: GraphEdge[]
}

export function createReplayApi(
  base = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api',
) {
  async function get<T>(path: string, signal: AbortSignal, params?: Record<string, string>) {
    const url = new URL(base.replace(/\/$/, '') + '/' + path, window.location.origin)
    url.search = new URLSearchParams(params).toString()
    const response = await fetch(url, { signal })
    if (!response.ok) {
      const body = await response.json().catch(() => null)
      throw new Error(body?.detail || 'API returned HTTP ' + response.status)
    }
    return await response.json() as T
  }
  return {
    health: (signal: AbortSignal) => get<{ status: 'ready' }>('health', signal),
    metadata: (signal: AbortSignal) => get<Metadata>('metadata', signal),
    observations: (signal: AbortSignal, timestamp: string, sensor: string) =>
      get<Observation[]>('observations', signal, { timestamp, sensor_id: sensor, history_steps: '12' }),
    networkObservations: (signal: AbortSignal, timestamp: string) =>
      get<Observation[]>('observations', signal, { timestamp }),
    spatialMetadata: (signal: AbortSignal) => get<SpatialMetadata>('spatial/metadata', signal),
    spatialRoads: (signal: AbortSignal) => get<HighwayGeometry>('spatial/roads', signal),
    forecast: (signal: AbortSignal, origin: string, sensor: string, model: Model, horizon: Horizon) =>
      get<Forecast>('forecasts', signal, {
        origin_timestamp: origin, sensor_id: sensor, model, horizon_minutes: String(horizon),
      }),
    networkForecast: (signal: AbortSignal, origin: string, model: Model, horizon: Horizon) =>
      get<NetworkForecast>('forecasts/network', signal, {
        origin_timestamp: origin, model, horizon_minutes: String(horizon),
      }),
    metrics: (signal: AbortSignal) => get<{ metrics: Metric[] }>('metrics', signal),
    graph: (signal: AbortSignal) => get<SensorGraph>('graph', signal),
  }
}

export type ReplayApi = ReturnType<typeof createReplayApi>

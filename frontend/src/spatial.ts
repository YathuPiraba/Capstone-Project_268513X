import type { HighwayGeometry, Observation, SpatialMetadata } from './api'
import type { MapMode } from './networkForecast'

export interface GeographicData {
  metadata: SpatialMetadata
  roads: HighwayGeometry
}

export const speedCategories = [
  { key: 'higher', label: '≥ 40 mph', description: 'Higher speed', color: '#2dd4bf', symbol: 'circle' },
  { key: 'moderate', label: '20–<40 mph', description: 'Moderate speed', color: '#f5bd63', symbol: 'circle' },
  { key: 'lower', label: 'Nonzero <20 mph', description: 'Lower speed', color: '#f47c78', symbol: 'circle' },
  { key: 'zero', label: 'Recorded zero', description: 'Recorded zero — meaning uncertain', color: '#baa5ff', symbol: 'diamond' },
  { key: 'missing', label: 'Unavailable', description: 'Unavailable observation', color: '#8092a9', symbol: 'emptyCircle' },
] as const

export function speedCategory(value: number | null | undefined) {
  if (value == null || !Number.isFinite(value)) return speedCategories[4]
  if (value === 0) return speedCategories[3]
  if (value < 20) return speedCategories[2]
  if (value < 40) return speedCategories[1]
  return speedCategories[0]
}

export function speedMarkerSize(value: number | null | undefined) {
  // Circle diameter is scaled visually over 0–80 mph; stored speeds are unchanged.
  if (value == null || !Number.isFinite(value) || value === 0) return 7.5
  return 5.5 + 5 * Math.max(0, Math.min(80, value)) / 80
}

const predictedCategories = [
  { ...speedCategories[0], label: '40–70 mph' }, speedCategories[1], { ...speedCategories[2], label: '>0–<20 mph' },
  { key: 'predicted-zero', label: 'Predicted zero', description: 'Predicted zero — model output', color: '#8cbcff', symbol: 'rect' },
  { key: 'negative', label: 'Negative', description: 'Negative prediction — outside observed range', color: '#f47c78', symbol: 'triangle' },
  { key: 'above70', label: '>70 mph', description: 'Prediction above 70 mph — outside observed range', color: '#2dd4bf', symbol: 'triangle' },
  { ...speedCategories[4], description: 'Unavailable prediction' },
] as const

const errorCategories = [
  { key: 'error-low', label: '<2 mph', description: 'Absolute error below 2 mph', color: '#76d5f8', symbol: 'circle' },
  { key: 'error-mid', label: '2–<5 mph', description: 'Absolute error 2 to below 5 mph', color: '#ada2ff', symbol: 'circle' },
  { key: 'error-high', label: '5–<10 mph', description: 'Absolute error 5 to below 10 mph', color: '#f5bd63', symbol: 'circle' },
  { key: 'error-largest', label: '≥10 mph', description: 'Absolute error at least 10 mph', color: '#f47c9c', symbol: 'circle' },
  { key: 'excluded', label: 'Excluded target', description: 'Recorded-zero target excluded by primary policy', color: '#64748b', symbol: 'rect' },
  { ...speedCategories[4], label: 'Unavailable error', description: 'Unavailable target or prediction' },
] as const

export function mapCategory(mode: MapMode, value: number | null | undefined, excluded = false) {
  if (mode === 'predicted') {
    if (value == null || !Number.isFinite(value)) return predictedCategories[6]
    if (value < 0) return predictedCategories[4]
    if (value > 70) return predictedCategories[5]
    if (value === 0) return predictedCategories[3]
    if (value < 20) return predictedCategories[2]
    if (value < 40) return predictedCategories[1]
    return predictedCategories[0]
  }
  if (mode === 'error') {
    if (excluded) return errorCategories[4]
    if (value == null || !Number.isFinite(value)) return errorCategories[5]
    if (value < 2) return errorCategories[0]
    if (value < 5) return errorCategories[1]
    if (value < 10) return errorCategories[2]
    return errorCategories[3]
  }
  return speedCategory(value)
}

export function mapLegend(mode: MapMode) {
  return mode === 'predicted' ? predictedCategories : mode === 'error' ? errorCategories : speedCategories
}

export function validateSnapshot(rows: Observation[], ids: string[], timestamp: string) {
  if (rows.length !== ids.length || rows.some((row, index) => row.sensor_id !== ids[index]
      || row.timestamp !== timestamp || (row.speed_mph !== null && !Number.isFinite(row.speed_mph)))) {
    throw new Error('Network observation timestamps or sensor order do not match the replay.')
  }
  return rows
}

export function validateGeography(metadata: SpatialMetadata, roads: HighwayGeometry, ids: string[]): GeographicData {
  if (metadata.sensors.length !== ids.length || new Set(ids).size !== ids.length ||
      metadata.sensors.some((sensor, index) => sensor.sensor_id !== ids[index] ||
        !Number.isFinite(sensor.latitude) || Math.abs(sensor.latitude) > 90 ||
        !Number.isFinite(sensor.longitude) || Math.abs(sensor.longitude) > 180)) {
    throw new Error('Geographic sensor locations do not match the replay sensor order.')
  }
  const source = metadata.provenance.roads
  const [south, west, north, east] = source.geometry_bounds
  const roadIds = new Set<number>()
  let vertices = 0
  if (![south, west, north, east].every(Number.isFinite) || south >= north || west >= east ||
      roads.type !== 'FeatureCollection' || !roads.features.length || roads.features.length !== source.feature_count) {
    throw new Error('The highway geometry does not match the verified geographic metadata.')
  }
  for (const feature of roads.features) {
    const points = feature.geometry.coordinates
    const id = feature.properties.osm_id
    if (feature.type !== 'Feature' || feature.geometry.type !== 'LineString' ||
        !Number.isInteger(id) || roadIds.has(id) || points.length < 2 ||
        !['motorway', 'motorway_link', 'trunk', 'trunk_link'].includes(feature.properties.highway) ||
        points.some(([lon, lat]) => !Number.isFinite(lon) || !Number.isFinite(lat) ||
          lon < west || lon > east || lat < south || lat > north)) {
      throw new Error('The highway extract contains invalid geographic features.')
    }
    roadIds.add(id)
    vertices += points.length
  }
  if (vertices !== source.vertex_count) throw new Error('The highway vertex count does not match the verified asset.')
  return { metadata, roads }
}

// Use a local equirectangular projection with the same units on both axes.
// The SVG is a static rendering of the actual line geometry, not a basemap tile.
export function projectGeography(data: GeographicData) {
  const [south, west, north, east] = data.metadata.provenance.roads.geometry_bounds
  const longitudeScale = Math.cos((south + north) / 2 * Math.PI / 180)
  const scale = 1000 / ((east - west) * longitudeScale)
  const height = (north - south) * scale
  const project = (longitude: number, latitude: number): [number, number] =>
    [(longitude - west) * longitudeScale * scale, (north - latitude) * scale]
  const path = data.roads.features.map(feature => feature.geometry.coordinates.map(([lon, lat], index) => {
    const [x, y] = project(lon, lat)
    return `${index === 0 ? 'M' : 'L'}${x.toFixed(3)} ${y.toFixed(3)}`
  }).join('')).join(' ')
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="${height}" viewBox="0 0 1000 ${height}"><path d="${path}" fill="none" stroke="#607489" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/></svg>`
  return { svg, project, aspectRatio: 1000 / height }
}

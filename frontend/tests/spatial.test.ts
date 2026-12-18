import { describe, expect, it } from 'vitest'
import { projectGeography, speedCategory, speedMarkerSize, validateSnapshot, validateGeography } from '../src/spatial'
import type { HighwayGeometry, SpatialMetadata } from '../src/api'

describe('geographic visualization', () => {
  it('varies the marker diameter continuously with observed speed without changing its category', () => {
    expect(speedMarkerSize(42)).toBeLessThan(speedMarkerSize(68))
    expect(speedCategory(42)).toEqual(speedCategory(68))
    expect(speedMarkerSize(80)).toBe(speedMarkerSize(100))
    expect(speedMarkerSize(null)).toBe(speedMarkerSize(0))
  })

  it.each([[65, 'higher'], [40, 'higher'], [39.9, 'moderate'], [20, 'moderate'],
    [19.9, 'lower'], [0, 'zero'], [null, 'missing'], [NaN, 'missing']] as const)(
    'assigns a fixed visualization band to %s', (speed, category) => {
      expect(speedCategory(speed).key).toBe(category)
    })

  it('checks timestamp and canonical sensor alignment while retaining recorded zero', () => {
    const timestamp = '2012-06-04T04:45:00'
    const rows = [{ sensor_id: '007', timestamp, speed_mph: 0 }, { sensor_id: '008', timestamp, speed_mph: null }]
    expect(validateSnapshot(rows, ['007', '008'], timestamp)).toEqual(rows)
    expect(() => validateSnapshot(rows, ['008', '007'], timestamp)).toThrow('sensor order')
    expect(() => validateSnapshot(rows, ['007', '008'], '2012-06-04T04:50:00')).toThrow('timestamps')
  })

  it('projects roads and sensors consistently with local geographic proportions', () => {
    const metadata: SpatialMetadata = {
      sensors: [{ sensor_id: '007', latitude: 34.1, longitude: -118.3 }],
      bounds: { south: 34, west: -119, north: 35, east: -118 },
      provenance: { roads: { feature_count: 1, vertex_count: 2, geometry_bounds: [34, -119, 35, -118],
        attribution: 'test', copyright_url: 'https://www.openstreetmap.org/copyright', sha256: 'test' } },
    }
    const roads: HighwayGeometry = { type: 'FeatureCollection', attribution: 'test', license: 'ODbL', features: [
      { type: 'Feature', properties: { osm_id: 1, highway: 'motorway' },
        geometry: { type: 'LineString', coordinates: [[-118.3, 34.1], [-118.2, 34.2]] } },
    ] }
    const data = validateGeography(metadata, roads, ['007'])
    const projection = projectGeography(data)
    const [x, y] = projection.project(-118.3, 34.1)
    expect(projection.svg).toContain(`M${x.toFixed(3)} ${y.toFixed(3)}`)
    expect(projection.project(-118.3, 34.2)[1]).toBeLessThan(y)
    const xDegree = projection.project(-118, 34)[0] - projection.project(-119, 34)[0]
    const yDegree = projection.project(-119, 34)[1] - projection.project(-119, 35)[1]
    expect(xDegree / yDegree).toBeCloseTo(Math.cos(34.5 * Math.PI / 180))
    expect(() => validateGeography(metadata, roads, ['different'])).toThrow('sensor order')
    expect(() => validateGeography(metadata, { ...roads, features: [] }, ['007'])).toThrow('geometry')
  })
})

import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { defineComponent, h, onMounted } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createReplayApi, type Horizon, type Observation, type ReplayApi } from '../src/api'
import { useReplay } from '../src/useReplay'
import { useNetworkForecast } from '../src/useNetworkForecast'
import App from '../src/App.vue'

vi.mock('../src/SpeedChart.vue', () => ({ __esModule: true, default: { render: () => null } }))
vi.mock('../src/GeographicMap.vue', () => ({ __esModule: true, default: defineComponent({
  props: ['selected', 'timestamp', 'readings', 'mode', 'geography'],
  emits: ['select-sensor'],
  setup(props, { emit }) {
    return () => h('button', { 'data-testid': 'map-selection', 'data-selected': props.selected,
      'data-timestamp': props.timestamp, 'data-mode': props.mode, onClick: () => emit('select-sensor', '007') }, 'Select map sensor')
  },
}) }))

const start = '2012-06-27T22:50:00'
const lastOrigin = '2012-06-27T22:55:00'
const end = '2012-06-27T23:55:00'
const tick = (origin: string, minutes: number) =>
  new Date(Date.parse(origin + 'Z') + minutes * 60_000).toISOString().slice(0, 19)

function fixture() {
  const mocks = {
    health: vi.fn<ReplayApi['health']>().mockResolvedValue({ status: 'ready' }),
    metadata: vi.fn<ReplayApi['metadata']>().mockResolvedValue({
      sensor_ids: ['773869', '007'],
      models: { persistence: 'Persistence', historical_average: 'Historical Average',
        xgboost: 'XGBoost', gru: 'GRU-128', dcrnn: 'DCGRU-64' },
      horizon_minutes: [15, 30, 60], cadence_minutes: 5, speed_unit: 'mph',
      forecast_origins: { start, end: lastOrigin },
      observations: { start: '2012-03-01T00:00:00', end },
    }),
    observations: vi.fn<ReplayApi['observations']>().mockImplementation(async (_signal, time, sensor) =>
      [{ timestamp: time, sensor_id: sensor, speed_mph: 0 }]),
    networkObservations: vi.fn<ReplayApi['networkObservations']>().mockImplementation(async (_signal, time) => [
      { timestamp: time, sensor_id: '773869', speed_mph: 0 }, { timestamp: time, sensor_id: '007', speed_mph: 56 },
    ]),
    spatialMetadata: vi.fn<ReplayApi['spatialMetadata']>().mockResolvedValue({
      sensors: [{ sensor_id: '773869', latitude: 34.15, longitude: -118.32 },
        { sensor_id: '007', latitude: 34.17, longitude: -118.25 }],
      bounds: { south: 34, west: -119, north: 35, east: -118 },
      provenance: { roads: { feature_count: 1, vertex_count: 2, geometry_bounds: [34, -119, 35, -118],
        attribution: 'OSM test', copyright_url: 'https://www.openstreetmap.org/copyright', sha256: 'test' } },
    }),
    spatialRoads: vi.fn<ReplayApi['spatialRoads']>().mockResolvedValue({
      type: 'FeatureCollection', attribution: 'OSM test', license: 'ODbL',
      features: [{ type: 'Feature', properties: { osm_id: 1, highway: 'motorway' },
        geometry: { type: 'LineString', coordinates: [[-118.32, 34.15], [-118.25, 34.17]] } }],
    }),
    forecast: vi.fn<ReplayApi['forecast']>().mockImplementation(async (_signal, origin, sensor, model, horizon) => ({
      sensor_id: sensor, model, horizon_minutes: horizon, origin_timestamp: origin,
      target_timestamp: tick(origin, horizon), prediction_mph: 42,
      actual_mph: 0, primary_nonzero_mask: false, finite_including_zero_mask: true,
    })),
    networkForecast: vi.fn<ReplayApi['networkForecast']>().mockImplementation(async (_signal, origin, model, horizon) => ({
      origin_timestamp: origin, target_timestamp: tick(origin, horizon), model, horizon_minutes: horizon,
      forecasts: [{ sensor_id: '773869', prediction_mph: 0 }, { sensor_id: '007', prediction_mph: 50 }],
    })),
    metrics: vi.fn<ReplayApi['metrics']>().mockResolvedValue({ metrics: [
      { model: 'dcrnn', model_label: 'DCGRU-64', horizon_minutes: 60,
        mask_policy: 'finite_nonzero_targets', mae_mph: 4, rmse_mph: 8, eligible_count: 10, excluded_count: 2 },
      { model: 'dcrnn', model_label: 'DCGRU-64', horizon_minutes: 15,
        mask_policy: 'all_finite_targets_including_zeros', mae_mph: 10, rmse_mph: 20, eligible_count: 12, excluded_count: 0 },
    ] }),
    graph: vi.fn<ReplayApi['graph']>().mockResolvedValue({sensor_ids:['773869','007'], adjacency_sha256:'fixture', edge_count:3, non_self_edge_count:1, self_loop_count:2, density_including_self:0.75, density_excluding_self:0.5, zero_non_self_in_degree:1, zero_non_self_out_degree:1, edges:[{source:'773869',target:'773869',weight:1},{source:'007',target:'007',weight:1},{source:'773869',target:'007',weight:0.5}]}),
  }
  return mocks
}

let wrapper: VueWrapper | undefined

async function setup(api = fixture()) {
  let replay!: ReturnType<typeof useReplay>
  let network!: ReturnType<typeof useNetworkForecast>
  wrapper = mount(defineComponent({
    setup() {
      replay = useReplay(api)
      network = useNetworkForecast(api, replay)
      onMounted(replay.connect)
      return () => h('div')
    },
  }))
  await flushPromises()
  return { replay, api, network }
}

afterEach(() => {
  wrapper?.unmount()
  wrapper = undefined
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('historical replay', () => {
  it('steps in five-minute increments, clamps the timeline, and stops at the final observation', async () => {
    const { replay, api } = await setup()
    vi.useFakeTimers()
    replay.setStep(-4)
    expect(replay.cursor.value).toBe(start)
    await replay.setStep(12)
    expect(replay.cursor.value).toBe('2012-06-27T23:50:00')
    await Promise.resolve()
    replay.togglePlayback()
    await vi.advanceTimersByTimeAsync(1000)
    expect(replay.cursor.value).toBe(end)
    expect(replay.playing.value).toBe(false)
    const calls = api.observations.mock.calls.length
    await vi.advanceTimersByTimeAsync(5000)
    expect(api.observations).toHaveBeenCalledTimes(calls)
    await replay.setStep(2000)
    expect(replay.cursor.value).toBe(end)
  })

  it('keeps the confirmed history visible while seeking and clears it on sensor change', async () => {
    const { replay, api } = await setup()
    let finish!: (rows: Awaited<ReturnType<ReplayApi['observations']>>) => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    replay.setStep(1)
    expect(replay.networkRequest.loading.value).toBe(true)
    expect(replay.history.value[0].timestamp).toBe(start)
    expect(replay.cursor.value).toBe(start)
    expect(replay.requestedCursor.value).toBe(lastOrigin)
    finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 45 }])
    await flushPromises()
    expect(replay.history.value[0].timestamp).toBe(lastOrigin)

    replay.setStep(0)
    expect(replay.history.value[0].timestamp).toBe(lastOrigin)
    expect(replay.cursor.value).toBe(lastOrigin)
    await flushPromises()
    expect(replay.history.value[0].timestamp).toBe(start)
    replay.sensor.value = '007'
    expect(replay.history.value).toEqual([])
    await flushPromises()
    expect(replay.history.value[0].sensor_id).toBe('007')
  })

  it('retrieves the exact preceding network observation after direct seeks and reuses cached snapshots', async () => {
    const { replay, api } = await setup()
    await replay.setStep(4)
    const time = tick(start, 15)
    expect(replay.previousNetworkRows.value).toEqual([])
    const prior = [{ timestamp: time, sensor_id: '773869', speed_mph: 64 },
      { timestamp: time, sensor_id: '007', speed_mph: 58.33 }]
    api.networkObservations.mockResolvedValueOnce(prior)
    const before = replay.networkRows.value
    await replay.loadPreviousNetwork()
    expect(api.networkObservations.mock.lastCall?.[1]).toBe(time)
    expect(replay.previousNetworkRows.value).toEqual(prior)
    expect(replay.cursor.value).toBe(tick(start, 20))
    expect(replay.networkRows.value).toBe(before)
    const calls = api.networkObservations.mock.calls.length
    await replay.loadPreviousNetwork()
    expect(api.networkObservations).toHaveBeenCalledTimes(calls)
  })

  it('ignores a superseded preceding-frame response after a newer direct seek', async () => {
    const { replay, api } = await setup()
    let finish!: (rows: Observation[]) => void
    api.networkObservations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const pending = replay.loadPreviousNetwork()
    const staleSignal = api.networkObservations.mock.lastCall![0]
    await replay.setStep(5)
    await replay.loadPreviousNetwork()
    expect(staleSignal.aborted).toBe(true)
    finish([{ timestamp: tick(start, -5), sensor_id: '773869', speed_mph: 1 },
      { timestamp: tick(start, -5), sensor_id: '007', speed_mph: 1 }])
    await pending
    expect(replay.previousNetworkRows.value.every(row => row.timestamp === tick(start, 20))).toBe(true)
    expect(replay.networkTimestamp.value).toBe(tick(start, 25))
  })

  it('does not request an observation before the supported dataset boundary', async () => {
    const api = fixture()
    const metadata = await api.metadata(new AbortController().signal)
    api.metadata.mockResolvedValue({ ...metadata, observations: { ...metadata.observations, start } })
    const { replay } = await setup(api)
    const calls = api.networkObservations.mock.calls.length
    await replay.loadPreviousNetwork()
    expect(replay.previousNetworkRows.value).toEqual([])
    expect(api.networkObservations).toHaveBeenCalledTimes(calls)
  })

  it('waits for observations before advancing playback again', async () => {
    const { replay, api } = await setup()
    vi.useFakeTimers()
    let finish!: () => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 0 }])
    }))
    replay.togglePlayback()
    await vi.advanceTimersByTimeAsync(5000)
    expect(replay.step.value).toBe(0)
    expect(replay.requestedStep.value).toBe(1)
    expect(api.observations).toHaveBeenCalledTimes(2)
    finish()
    await vi.advanceTimersByTimeAsync(1000)
    expect(replay.step.value).toBe(2)
  })

  it('allows both scopes to forecast from the committed frame during automatic playback', async () => {
    const { replay, api, network } = await setup()
    vi.useFakeTimers()
    let finish!: () => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 45 }])
    }))
    replay.togglePlayback()
    await vi.advanceTimersByTimeAsync(1000)
    expect(replay.seeking.value).toBe(true)
    expect(replay.cursor.value).toBe(start)
    expect(replay.canRequestForecast.value).toBe(true)
    await replay.requestForecast()
    await network.requestPin()
    expect(api.forecast.mock.calls.every(call => call[1] === start)).toBe(true)
    expect(api.networkForecast.mock.lastCall?.[1]).toBe(start)
    expect(replay.active.value?.origin).toBe(start)
    expect(network.visiblePin.value?.origin_timestamp).toBe(start)
    replay.togglePlayback()
    expect(replay.canRequestForecast.value).toBe(false)
    finish()
    await vi.advanceTimersByTimeAsync(0)
    expect(replay.cursor.value).toBe(lastOrigin)
    expect(replay.canRequestForecast.value).toBe(true)
    await replay.setStep(replay.lastStep.value)
    expect(replay.canRequestForecast.value).toBe(false)
  })

  it.each<Horizon>([15, 30, 60])('gates all case fields and rewinds at +%i minutes', async horizon => {
    const { replay, api } = await setup()
    await replay.setStep(replay.lastStep.value)
    expect(replay.withinOrigins.value).toBe(false)
    replay.horizon.value = horizon
    await replay.requestForecast()
    expect(api.forecast).not.toHaveBeenCalled()
    await replay.setStep(replay.finalOriginStep.value)
    expect(replay.cursor.value).toBe(lastOrigin)
    expect(replay.withinOrigins.value).toBe(true)
    await replay.requestForecast()
    expect(api.forecast).toHaveBeenCalledTimes(5)
    const targetStep = 1 + horizon / 5
    await replay.setStep(targetStep - 1)
    expect(replay.active.value?.origin).toBe(lastOrigin)
    expect(replay.active.value?.target).toBe(tick(lastOrigin, horizon))
    for (const row of replay.cases.value) {
      expect(row).toMatchObject({ actual: null, error: null, primary: null, sensitivity: null, arrived: false })
    }
    await replay.setStep(targetStep)
    expect(replay.active.value).toMatchObject({ actual: 0, error: 42, primary: false, sensitivity: true, arrived: true })
    expect(replay.withinOrigins.value).toBe(false)
    await replay.requestForecast()
    expect(api.forecast).toHaveBeenCalledTimes(5)
    await replay.setStep(targetStep - 1)
    expect(replay.active.value).toMatchObject({ actual: null, error: null, arrived: false })
  })

  it('hides forecast outcomes immediately during a pending rewind', async () => {
    const { replay, api } = await setup()
    await replay.setStep(1)
    await replay.requestForecast()
    await replay.setStep(replay.lastStep.value)
    expect(replay.active.value?.arrived).toBe(true)
    let finish!: (rows: Awaited<ReturnType<ReplayApi['observations']>>) => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const rewind = replay.setStep(1)
    expect(replay.cursor.value).toBe(end)
    expect(replay.requestedCursor.value).toBe(lastOrigin)
    expect(replay.active.value).toMatchObject({ actual: null, error: null, primary: null, sensitivity: null })
    finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 45 }])
    await rewind
    expect(replay.cursor.value).toBe(lastOrigin)
    expect(replay.active.value?.arrived).toBe(false)
  })

  it('bounds chart markers to recent history and the selected future horizon without losing the pin', async () => {
    const api = fixture()
    const firstOrigin = '2012-06-04T06:00:00'
    const metadata = await api.metadata(new AbortController().signal)
    api.metadata.mockResolvedValue({ ...metadata, forecast_origins: { start: firstOrigin, end: lastOrigin } })
    api.observations.mockImplementation(async (_signal, time, sensor) =>
      Array.from({ length: 12 }, (_, index) => ({
        timestamp: tick(time, (index - 11) * 5), sensor_id: sensor, speed_mph: 40,
      })))
    const { replay } = await setup(api)
    replay.setStep(12)
    await flushPromises()
    await replay.requestForecast()
    const target = tick(firstOrigin, 120)
    expect(replay.chartMarker.value).toMatchObject({ target, actual: null })

    replay.setStep(24)
    await flushPromises()
    expect(replay.chartMarker.value).toMatchObject({ actual: 0 })

    replay.setStep(replay.lastStep.value)
    await flushPromises()
    expect(replay.history.value).toHaveLength(12)
    expect(replay.chartMarker.value).toBeUndefined()
    expect(replay.active.value).toMatchObject({ target, actual: 0 })
    expect(replay.withinOrigins.value).toBe(false)

    replay.setStep(0)
    await flushPromises()
    expect(replay.chartMarker.value).toBeUndefined()
    expect(replay.active.value).toBeUndefined()
    expect(replay.hasSensorPin.value).toBe(true)

    replay.setStep(12)
    await flushPromises()
    expect(replay.chartMarker.value).toMatchObject({ target, actual: null })
    replay.sensor.value = '007'
    await flushPromises()
    expect(replay.chartMarker.value).toBeUndefined()
  })

  it('hides the selected-sensor forecast immediately before origin, restores it, and clears it independently', async () => {
    const { replay, api, network } = await setup()
    await replay.setStep(1)
    await replay.requestForecast()
    await network.requestPin()
    expect(replay.cases.value).toHaveLength(5)
    await replay.setStep(replay.lastStep.value)
    let finish!: (rows: Observation[]) => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const rewind = replay.setStep(0)
    expect(replay.cursor.value).toBe(end)
    expect(replay.cases.value).toEqual([])
    expect(replay.active.value).toBeUndefined()
    expect(replay.chartMarker.value).toBeUndefined()
    expect(replay.hasSensorPin.value).toBe(true)
    finish([{ timestamp: start, sensor_id: '773869', speed_mph: 45 }])
    await rewind
    expect(replay.cases.value).toEqual([])
    await replay.setStep(1)
    expect(replay.cases.value).toHaveLength(5)
    expect(replay.active.value?.origin).toBe(lastOrigin)
    expect(replay.active.value?.actual).toBeNull()
    expect(api.forecast).toHaveBeenCalledTimes(5)
    replay.clearForecast()
    expect(replay.hasSensorPin.value).toBe(false)
    expect(replay.cases.value).toEqual([])
    expect(network.visiblePin.value?.origin_timestamp).toBe(lastOrigin)
  })

  it('keeps zero history and distinguishes a missing target from zero', async () => {
    const { replay, api } = await setup()
    expect(replay.history.value[0].speed_mph).toBe(0)
    api.observations.mockResolvedValueOnce([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: null }])
    api.forecast.mockImplementation(async (_signal, origin, sensor, model, horizon) => ({
      origin_timestamp: origin, target_timestamp: tick(origin, horizon), sensor_id: sensor,
      horizon_minutes: horizon, model, prediction_mph: 0, actual_mph: null,
      primary_nonzero_mask: false, finite_including_zero_mask: false,
    }))
    await replay.setStep(1)
    await replay.requestForecast()
    expect(replay.history.value[0].speed_mph).toBeNull()
    await replay.setStep(replay.lastStep.value)
    expect(replay.active.value).toMatchObject({ arrived: true, actual: null, error: null, sensitivity: false })
  })

  it('cancels and ignores stale observation responses and cancels pending work on unmount', async () => {
    const { replay, api } = await setup()
    let finish!: (rows: Awaited<ReturnType<ReplayApi['observations']>>) => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    replay.setStep(1)
    const previous = api.observations.mock.lastCall![0]
    replay.sensor.value = '007'
    await flushPromises()
    expect(previous.aborted).toBe(true)
    finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 99 }])
    await flushPromises()
    expect(replay.history.value[0]).toMatchObject({ sensor_id: '007', speed_mph: 0 })
    api.observations.mockImplementationOnce(() => new Promise(() => {}))
    replay.setStep(2)
    const pending = api.observations.mock.lastCall![0]
    wrapper?.unmount()
    wrapper = undefined
    expect(pending.aborted).toBe(true)
  })

  it('preserves the pin after a failed replacement and replaces only on success', async () => {
    const { replay, api } = await setup()
    await replay.requestForecast()
    replay.model.value = 'gru'
    replay.horizon.value = 30
    expect(replay.active.value).toMatchObject({ model: 'dcrnn', horizon: 60 })
    await replay.setStep(1)
    api.forecast.mockRejectedValueOnce(new Error('Unavailable'))
    const replacement = replay.requestForecast()
    expect(replay.active.value?.model).toBe('dcrnn')
    await replacement
    expect(replay.forecastRequest.error.value).toBe('Unavailable')
    expect(replay.active.value).toMatchObject({ origin: start, model: 'dcrnn', horizon: 60 })
    await replay.requestForecast()
    expect(replay.active.value).toMatchObject({ origin: lastOrigin, model: 'gru', horizon: 30 })
  })

  it('ignores a forecast batch superseded by a selection change', async () => {
    const { replay, api } = await setup()
    await replay.requestForecast()
    let finish!: () => void
    const original = api.forecast.getMockImplementation()!
    api.forecast.mockImplementationOnce(async (...args) => {
      await new Promise<void>(resolve => { finish = resolve })
      return original(...args)
    })
    replay.sensor.value = '007'
    const request = replay.requestForecast()
    const previous = api.forecast.mock.lastCall![0]
    replay.model.value = 'gru'
    expect(previous.aborted).toBe(true)
    await replay.requestForecast()
    finish()
    await request
    expect(replay.active.value).toMatchObject({ sensor: '007', model: 'gru' })
  })

  it('filters published metrics by horizon and policy', async () => {
    const { replay } = await setup()
    expect(replay.metricRows.value[0].mae_mph).toBe(4)
    replay.metricHorizon.value = 15
    expect(replay.metricRows.value).toEqual([])
    replay.policy.value = 'all_finite_targets_including_zeros'
    expect(replay.metricRows.value[0].mae_mph).toBe(10)
  })

  it('recovers unavailable startup and failed data requests on retry', async () => {
    const api = fixture()
    api.health.mockRejectedValueOnce(new Error('Offline'))
    api.observations.mockRejectedValueOnce(new Error('Failed history'))
    api.metrics.mockRejectedValueOnce(new Error('Failed metrics'))
    const { replay } = await setup(api)
    expect(replay.startup.error.value).toBe('Offline')
    await replay.connect()
    expect(replay.startup.error.value).toBe('')
    expect(replay.historyRequest.error.value).toBe('Failed history')
    expect(replay.metricsRequest.error.value).toBe('Failed metrics')
    await Promise.all([replay.loadHistory(), replay.loadMetrics()])
    expect(replay.history.value).toHaveLength(1)
    expect(replay.metricRows.value).toHaveLength(1)
    expect(replay.historyRequest.error.value).toBe('')
  })

  it('loads geography once and keeps snapshot updates independent of sensor selection', async () => {
    const { replay, api } = await setup()
    expect(replay.geography.value?.metadata.sensors).toHaveLength(2)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([0, 56])
    replay.sensor.value = '007'
    await flushPromises()
    expect(api.networkObservations).toHaveBeenCalledTimes(1)
    replay.setStep(1)
    await flushPromises()
    expect(replay.networkRows.value[0].timestamp).toBe(lastOrigin)
    expect(api.spatialMetadata).toHaveBeenCalledTimes(1)
    expect(api.spatialRoads).toHaveBeenCalledTimes(1)
  })

  it('retains the current network while advancing and ignores superseded responses', async () => {
    const { replay, api } = await setup()
    let resolve!: (rows: Awaited<ReturnType<ReplayApi['networkObservations']>>) => void
    api.networkObservations.mockImplementationOnce(() => new Promise(done => { resolve = done }))
    const previous = replay.networkRows.value
    replay.setStep(1)
    expect(replay.networkRows.value).toBe(previous)
    expect(replay.networkTimestamp.value).toBe(start)
    const staleSignal = api.networkObservations.mock.lastCall![0]
    replay.setStep(0)
    await flushPromises()
    expect(staleSignal.aborted).toBe(true)
    resolve([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 99 },
      { timestamp: lastOrigin, sensor_id: '007', speed_mph: 99 }])
    await flushPromises()
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([0, 56])
    expect(replay.networkRows.value.every(row => row.timestamp === start)).toBe(true)
  })

  it('commits complete frames while seeking forward or backward', async () => {
    const { replay, api } = await setup()
    let finish!: (rows: Awaited<ReturnType<ReplayApi['networkObservations']>>) => void
    api.networkObservations.mockImplementationOnce(() => new Promise(done => { finish = done }))
    replay.setStep(2)
    expect(replay.networkTimestamp.value).toBe(start)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([0, 56])
    const next = tick(start, 10)
    finish([{ timestamp: next, sensor_id: '773869', speed_mph: 35 },
      { timestamp: next, sensor_id: '007', speed_mph: 63 }])
    await flushPromises()
    expect(replay.networkTimestamp.value).toBe(next)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([35, 63])

    api.networkObservations.mockImplementationOnce(() => new Promise(done => { finish = done }))
    replay.setStep(1)
    expect(replay.networkTimestamp.value).toBe(next)
    expect(replay.cursor.value).toBe(next)
    expect(replay.requestedCursor.value).toBe(lastOrigin)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([35, 63])
    finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 0 },
      { timestamp: lastOrigin, sensor_id: '007', speed_mph: 56 }])
    await flushPromises()
    expect(replay.networkTimestamp.value).toBe(lastOrigin)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([0, 56])
    const calls = api.networkObservations.mock.calls.length
    await replay.setStep(0)
    expect(replay.networkTimestamp.value).toBe(start)
    expect(replay.networkRows.value.map(row => row.speed_mph)).toEqual([0, 56])
    expect(api.networkObservations).toHaveBeenCalledTimes(calls)
  })

  it('rejects incompatible snapshots and coordinates, and allows retries', async () => {
    const api = fixture()
    api.spatialMetadata.mockResolvedValueOnce({ ...(await api.spatialMetadata(new AbortController().signal)), sensors: [] })
    api.networkObservations.mockResolvedValueOnce([{ timestamp: start, sensor_id: '007', speed_mph: 12 }])
    const { replay } = await setup(api)
    expect(replay.geography.value).toBeUndefined()
    expect(replay.geographyRequest.error.value).toContain('sensor order')
    expect(replay.networkRequest.error.value).toContain('timestamps or sensor order')
    expect(replay.networkRows.value).toEqual([])
    await Promise.all([replay.loadGeography(), replay.loadNetwork()])
    expect(replay.geography.value?.metadata.sensors).toHaveLength(2)
    expect(replay.networkRows.value).toHaveLength(2)
  })

  it('retains the confirmed frame on failed seeks and retries the requested time', async () => {
    const { replay, api } = await setup()
    api.observations.mockRejectedValueOnce(new Error('History unavailable'))
    await replay.setStep(2)
    expect(replay.cursor.value).toBe(start)
    expect(replay.networkTimestamp.value).toBe(start)
    expect(replay.history.value[0].timestamp).toBe(start)
    expect(replay.networkRequest.error.value).toBe('History unavailable')
    api.observations.mockResolvedValueOnce([])
    await replay.loadNetwork()
    expect(replay.cursor.value).toBe(start)
    expect(replay.networkRequest.error.value).toContain('does not match')
    await replay.loadNetwork()
    expect(replay.cursor.value).toBe(tick(start, 10))
    expect(replay.history.value[0].timestamp).toBe(replay.cursor.value)
    expect(replay.networkTimestamp.value).toBe(replay.cursor.value)
    expect(replay.networkRequest.error.value).toBe('')
  })

  it('pins a network forecast, gates map modes and derives both policies from exact target observations', async () => {
    const { replay, api, network } = await setup()
    await replay.setStep(1)
    replay.horizon.value = 15
    await replay.requestForecast()
    await network.requestPin()
    expect(network.visiblePin.value).toMatchObject({ origin_timestamp: lastOrigin, target_timestamp: tick(lastOrigin, 15) })
    expect(network.mode.value).toBe('predicted')
    expect(network.displayedRows.value.map(row => row.value)).toEqual([0, 50])
    expect(network.modeAvailable('actual')).toBe(false)
    expect(network.modeAvailable('error')).toBe(false)
    expect(network.evaluation.value).toBeUndefined()
    expect(api.networkObservations.mock.calls.every(([, time]) => time < tick(lastOrigin, 15))).toBe(true)
    expect(replay.active.value?.prediction).toBe(42)

    await replay.setStep(4)
    await flushPromises()
    expect(network.modeAvailable('actual')).toBe(true)
    expect(network.modeAvailable('error')).toBe(true)
    network.mode.value = 'actual'
    expect(network.displayedRows.value.map(row => row.value)).toEqual([0, 56])
    network.mode.value = 'error'
    expect(network.displayedRows.value).toEqual([{ sensor_id: '773869', value: null, excluded: true },
      { sensor_id: '007', value: 6, excluded: false }])
    expect(network.evaluation.value).toMatchObject({ eligible: 1, excluded: 1, mae: 6, rmse: 6 })
    network.evaluationPolicy.value = 'all_finite_targets_including_zeros'
    expect(network.displayedRows.value.map(row => row.value)).toEqual([0, 6])
    expect(network.evaluation.value).toMatchObject({ eligible: 2, excluded: 0, mae: 3, rmse: Math.sqrt(18) })

    api.networkObservations.mockResolvedValueOnce([{ sensor_id: '773869', timestamp: tick(lastOrigin, 20), speed_mph: 10 },
      { sensor_id: '007', timestamp: tick(lastOrigin, 20), speed_mph: 75 }])
    await replay.setStep(5)
    expect(network.displayedRows.value.map(row => row.value)).toEqual([0, 6])
    expect(network.displayedTime.value).toBe(tick(lastOrigin, 15))
    await replay.setStep(3)
    expect(network.mode.value).toBe('observed')
    expect(network.evaluation.value).toBeUndefined()
    expect(network.modeAvailable('predicted')).toBe(true)
    await replay.setStep(0)
    expect(network.visiblePin.value).toBeUndefined()
    expect(network.modeAvailable('predicted')).toBe(false)
    await replay.setStep(4)
    await flushPromises()
    expect(network.evaluation.value?.mae).toBe(3)
    expect(api.networkObservations.mock.calls.filter(([, time]) => time === tick(lastOrigin, 15))).toHaveLength(1)
    network.clearPin()
    expect(network.visiblePin.value).toBeUndefined()
    expect(replay.active.value?.prediction).toBe(42)
  })

  it('fetches the exact pinned target on a jump past it and ignores canceled target responses', async () => {
    const { replay, api, network } = await setup()
    replay.horizon.value = 15
    await network.requestPin()
    const target = tick(start, 15)
    let finish!: (rows: Awaited<ReturnType<ReplayApi['networkObservations']>>) => void
    const original = api.networkObservations.getMockImplementation()!
    api.networkObservations.mockImplementation(async (...args) => args[1] === target
      ? new Promise(resolve => { finish = resolve }) : original(...args))
    await replay.setStep(5)
    await flushPromises()
    expect(network.targetRequest.loading.value).toBe(true)
    const stale = api.networkObservations.mock.lastCall![0]
    expect(api.networkObservations.mock.lastCall![1]).toBe(target)
    await replay.setStep(1)
    await flushPromises()
    expect(stale.aborted).toBe(true)
    finish([{ timestamp: target, sensor_id: '773869', speed_mph: 99 }, { timestamp: target, sensor_id: '007', speed_mph: 99 }])
    await flushPromises()
    expect(network.evaluation.value).toBeUndefined()
    api.networkObservations.mockImplementation(original)
    await replay.setStep(5)
    await flushPromises()
    expect(network.evaluation.value?.rows[0].actual).toBe(0)
    expect(network.selectedEvaluation.value?.eligible).toBe(false)
  })

  it('preserves the previous network pin on invalid requests and cancels replacement when cleared', async () => {
    const { replay, api, network } = await setup()
    await network.requestPin()
    const pin = network.visiblePin.value
    replay.model.value = 'gru'
    replay.horizon.value = 30
    expect(network.visiblePin.value).toBe(pin)
    const valid = await api.networkForecast(new AbortController().signal, start, 'gru', 30)
    api.networkForecast.mockResolvedValueOnce({ ...valid, forecasts: [...valid.forecasts].reverse() })
    await network.requestPin()
    expect(network.request.error.value).toContain('canonical sensor order')
    expect(network.visiblePin.value).toBe(pin)
    let finish!: (value: typeof valid) => void
    api.networkForecast.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const pending = network.requestPin()
    const signal = api.networkForecast.mock.lastCall![0]
    network.clearPin()
    expect(signal.aborted).toBe(true)
    finish(valid)
    await pending
    expect(network.visiblePin.value).toBeUndefined()
    expect(network.mode.value).toBe('observed')
    await replay.setStep(replay.lastStep.value)
    const count = api.networkForecast.mock.calls.length
    await network.requestPin()
    expect(api.networkForecast).toHaveBeenCalledTimes(count)
  })
})

it('passes a naive timestamp, sensor string and cancellation signal to the configured API', async () => {
  const fetch = vi.fn().mockResolvedValue({ ok: false, json: async () => ({ detail: 'Invalid timestamp' }) })
  vi.stubGlobal('fetch', fetch)
  const api = createReplayApi('http://localhost:9000/custom/api/')
  const signal = new AbortController().signal
  await expect(api.forecast(signal, lastOrigin, '007', 'dcrnn', 60)).rejects.toThrow('Invalid timestamp')
  const [url, options] = fetch.mock.calls[0]
  expect(url.pathname).toBe('/custom/api/forecasts')
  expect(url.searchParams.get('sensor_id')).toBe('007')
  expect(url.searchParams.get('origin_timestamp')).toBe(lastOrigin)
  expect(options.signal).toBe(signal)
})


function mockBrowserApi(api: ReturnType<typeof fixture>) {
  vi.stubGlobal('fetch', vi.fn(async (...args: [URL, { signal: AbortSignal }]) => {
    const [url, { signal }] = args
    const params = url.searchParams
    const data = {
      '/api/health': () => api.health(signal),
      '/api/metadata': () => api.metadata(signal),
      '/api/metrics': () => api.metrics(signal),
      '/api/graph': () => api.graph(signal),
      '/api/observations': () => params.has('sensor_id')
        ? api.observations(signal, params.get('timestamp')!, params.get('sensor_id')!)
        : api.networkObservations(signal, params.get('timestamp')!),
      '/api/spatial/metadata': () => api.spatialMetadata(signal),
      '/api/spatial/roads': () => api.spatialRoads(signal),
      '/api/forecasts': () => api.forecast(signal, params.get('origin_timestamp')!, params.get('sensor_id')!,
        params.get('model') as Parameters<ReplayApi['forecast']>[3], Number(params.get('horizon_minutes')) as Horizon),
      '/api/forecasts/network': () => api.networkForecast(signal, params.get('origin_timestamp')!,
        params.get('model') as Parameters<ReplayApi['networkForecast']>[2], Number(params.get('horizon_minutes')) as Horizon),
    }[url.pathname]
    if (!data) throw new Error('Unexpected request: ' + url.pathname)
    return { ok: true, json: data }
  }))
}

it('disables requests after the final origin and re-enables the button when jumping back', async () => {
  mockBrowserApi(fixture())
  wrapper = mount(App)
  await flushPromises()
  const request = wrapper.findAll('button').find(button => button.text() === 'Request forecast')!
  const jump = wrapper.findAll('button').find(button => button.text() === 'Jump to final forecast origin')!
  const timeline = wrapper.get<HTMLInputElement>('#timeline')
  await timeline.setValue(timeline.element.max)
  await flushPromises()
  expect(request.element.disabled).toBe(true)
  expect(wrapper.get('#forecast-unavailable').text()).toContain('2012-06-27 22:55:00')

  await jump.trigger('click')
  await flushPromises()
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe('2012-06-27 22:55:00')
  expect(request.element.disabled).toBe(false)
  expect(wrapper.find('#forecast-unavailable').exists()).toBe(false)
})

it('synchronizes map clicks, sensor search, selected observation and replay timestamp', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  const marker = wrapper.get('[data-testid="map-selection"]')
  const select = wrapper.get<HTMLSelectElement>('select[aria-label="Selected sensor"]')
  expect(select.element.value).toBe('773869')
  expect(wrapper.get('[data-testid="network-zeros"]').text()).toBe('1')
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toContain('0.00')
  await marker.trigger('click')
  await flushPromises()
  expect(select.element.value).toBe('007')
  expect(api.observations.mock.lastCall![2]).toBe('007')
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toContain('56.00')
  await wrapper.get('input[type="search"]').setValue('773869')
  await select.setValue('773869')
  await flushPromises()
  expect(marker.attributes('data-selected')).toBe('773869')
  await wrapper.get('button[aria-label="Next five minutes"]').trigger('click')
  await flushPromises()
  expect(marker.attributes('data-timestamp')).toBe(lastOrigin)
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(lastOrigin.replace('T', ' '))
  expect(api.networkObservations).toHaveBeenCalledTimes(2)
})

it('shows geographic and snapshot failure states with retry controls', async () => {
  const api = fixture()
  api.spatialRoads.mockRejectedValueOnce(new Error('Roads unavailable'))
  api.networkObservations.mockRejectedValueOnce(new Error('Snapshot unavailable'))
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  expect(wrapper.text()).toContain('Roads unavailable')
  expect(wrapper.text()).toContain('Snapshot unavailable')
  expect(wrapper.find('[data-testid="map-selection"]').exists()).toBe(false)
  await wrapper.findAll('button').find(button => button.text() === 'Retry geography')!.trigger('click')
  await wrapper.findAll('button').find(button => button.text() === 'Retry network observations')!.trigger('click')
  await flushPromises()
  expect(wrapper.find('[data-testid="map-selection"]').exists()).toBe(true)
  expect(wrapper.get('[data-testid="network-zeros"]').text()).toBe('1')
})

it('keeps the map, summary and sensor reading visible during a delayed forward update', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  let finish!: (rows: Awaited<ReturnType<ReplayApi['networkObservations']>>) => void
  api.networkObservations.mockImplementationOnce(() => new Promise(done => { finish = done }))
  await wrapper.get('button[aria-label="Next five minutes"]').trigger('click')
  await flushPromises()
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(start.replace('T', ' '))
  expect(wrapper.get('[data-testid="seek-status"]').text()).toContain(lastOrigin.replace('T', ' '))
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(start.replace('T', ' '))
  expect(wrapper.get('[data-testid="map-selection"]').attributes('data-timestamp')).toBe(start)
  expect(wrapper.get('[data-testid="network-available"]').text()).toBe('2 / 2')
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toContain('0.00')
  expect(wrapper.text()).not.toContain('Loading current observations')
  finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 35 },
    { timestamp: lastOrigin, sensor_id: '007', speed_mph: 50 }])
  await flushPromises()
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(lastOrigin.replace('T', ' '))
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toContain('35.00')
})

it('keeps a complete verified frame visible while the timeline seeks backward to an uncached time', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  const timeline = wrapper.get<HTMLInputElement>('#timeline')
  await timeline.setValue(4)
  await flushPromises()
  const confirmed = tick(start, 20)
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(confirmed.replace('T', ' '))

  let finishNetwork!: (rows: Awaited<ReturnType<ReplayApi['networkObservations']>>) => void
  let finishHistory!: (rows: Awaited<ReturnType<ReplayApi['observations']>>) => void
  api.networkObservations.mockImplementationOnce(() => new Promise(done => { finishNetwork = done }))
  api.observations.mockImplementationOnce(() => new Promise(done => { finishHistory = done }))
  await timeline.setValue(1)
  await flushPromises()
  expect(timeline.element.value).toBe('1')
  expect(wrapper.get('[data-testid="seek-status"]').text()).toContain(lastOrigin.replace('T', ' '))
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(confirmed.replace('T', ' '))
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(confirmed.replace('T', ' '))
  expect(wrapper.get('[data-testid="network-available"]').text()).toBe('2 / 2')
  expect(wrapper.text()).toContain(`As of ${confirmed.replace('T', ' ')}`)
  expect(wrapper.text()).not.toContain('Loading current observations')
  expect(wrapper.text()).not.toContain('Loading observations')

  finishNetwork([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 35 },
    { timestamp: lastOrigin, sensor_id: '007', speed_mph: 50 }])
  await flushPromises()
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(confirmed.replace('T', ' '))
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(confirmed.replace('T', ' '))
  finishHistory([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 35 }])
  await flushPromises()
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(lastOrigin.replace('T', ' '))
  expect(wrapper.get('[data-testid="map-timestamp"]').text()).toBe(lastOrigin.replace('T', ' '))
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toContain('35.00')
  expect(wrapper.text()).toContain(`As of ${lastOrigin.replace('T', ' ')}`)
})

it('requests a network pin through the shared scope controls and reveals evaluation only at the target', async () => {
  mockBrowserApi(fixture())
  wrapper = mount(App)
  await flushPromises()
  await wrapper.findAll('button').find(button => button.text() === 'Entire network')!.trigger('click')
  await wrapper.findAll('button').find(button => button.text() === 'Request network forecast')!.trigger('click')
  await flushPromises()
  expect(wrapper.get('[data-testid="network-pin"]').text()).toContain('DCGRU-64')
  expect(wrapper.get('[data-testid="map-selection"]').attributes('data-mode')).toBe('predicted')
  expect(wrapper.text()).toContain(`Forecast for ${tick(start, 60).replace('T', ' ')}`)
  expect(wrapper.get('#case-title').text()).toBe('Selected-sensor forecast comparison')
  expect(wrapper.find('[data-testid="network-evaluation"]').exists()).toBe(false)
  expect(wrapper.findAll('button').find(button => button.text() === 'Target actual')!.element.disabled).toBe(true)
  const timeline = wrapper.get<HTMLInputElement>('#timeline')
  await timeline.setValue(12)
  await flushPromises()
  expect(wrapper.get('[data-testid="network-mae"]').text()).toContain('6.000')
  await wrapper.findAll('button').find(button => button.text() === 'Absolute error')!.trigger('click')
  expect(wrapper.get('[data-testid="map-selection"]').attributes('data-mode')).toBe('error')
  expect(wrapper.get('[data-testid="selected-speed"]').text()).toBe('Excluded')
  await wrapper.findAll('select').find(select => select.element.options[0]?.text === 'Primary · finite, nonzero')!.setValue('all_finite_targets_including_zeros')
  expect(wrapper.get('[data-testid="network-mae"]').text()).toContain('3.000')
  await timeline.setValue(0)
  await flushPromises()
  expect(wrapper.find('[data-testid="network-evaluation"]').exists()).toBe(false)
  expect(wrapper.get('[data-testid="map-selection"]').attributes('data-mode')).toBe('observed')
})

it('preserves the replay and independent forecast pins across the four sections and fetches graph once', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  const button = (label: string) => wrapper!.findAll('button').find(item => item.text() === label)!
  await button('Request forecast').trigger('click')
  await flushPromises()
  await button('Entire network').trigger('click')
  await button('Request network forecast').trigger('click')
  await flushPromises()
  const control = wrapper.get('[aria-label="Control Center"]')
  const comparison = control.get('[aria-labelledby="case-title"]')
  expect(comparison.isVisible()).toBe(true)
  expect(comparison.get('tbody').findAll('tr')).toHaveLength(5)
  expect(comparison.get('thead').text()).not.toContain('Actual (mph)')
  await button('View selected-sensor comparison').trigger('click')
  expect(control.isVisible()).toBe(true)
  await button('Model Arena').trigger('click')
  const arena = wrapper.get('[aria-label="Model Arena"]')
  expect(arena.isVisible()).toBe(true)
  expect(arena.find('[aria-labelledby="case-title"]').exists()).toBe(false)
  expect(arena.get('#metrics-title').text()).toBe('Locked-test performance')
  await button('Graph Intelligence').trigger('click')
  await flushPromises()
  expect(wrapper.get('[aria-label="Graph Intelligence"]').text()).toContain('Incoming 0 · Outgoing 1')
  await button('007').trigger('click')
  await flushPromises()
  await button('Research & Evaluation').trigger('click')
  expect(wrapper.get('[aria-label="Research and Evaluation"]').isVisible()).toBe(true)
  await button('Graph Intelligence').trigger('click')
  await flushPromises()
  expect(api.graph).toHaveBeenCalledTimes(1)
  await button('Control Center').trigger('click')
  expect(wrapper.get('[data-testid="cursor"]').text()).toBe(start.replace('T',' '))
  expect(wrapper.get('[data-testid="network-pin"]').text()).toContain('DCGRU-64')
  expect(wrapper.get('[aria-label="Control Center"]').text()).toContain('Sensor 773869 · DCGRU-64')
  expect(wrapper.get('[data-testid="map-selection"]').attributes('data-selected')).toBe('007')
  await wrapper.get<HTMLInputElement>('#timeline').setValue(12)
  await flushPromises()
  expect(comparison.get('thead').text()).toContain('Actual (mph)')
  await wrapper.get<HTMLInputElement>('#timeline').setValue(11)
  await flushPromises()
  expect(comparison.get('thead').text()).not.toContain('Actual (mph)')
})

it('shows Graph Intelligence speed changes from an uncached preceding observation on first navigation', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  api.networkObservations.mockResolvedValueOnce([
    {timestamp: tick(start,-5),sensor_id:'773869',speed_mph:0},
    {timestamp: tick(start,-5),sensor_id:'007',speed_mph:60},
  ])
  await wrapper.findAll('button').find(button => button.text() === 'Graph Intelligence')!.trigger('click')
  await flushPromises()
  const graph = wrapper.get('[aria-label="Graph Intelligence"]')
  expect(api.networkObservations.mock.lastCall?.[1]).toBe(tick(start,-5))
  expect(graph.get('tbody tr').text()).toContain('-4.00')
  expect(graph.get('tbody tr td:last-child').classes()).toContain('text-[#f08383]')
  expect(graph.get('tbody tr td[title]').attributes('title')).toContain('configured graph relationship')
  expect(graph.get('.neighbor-table').attributes('tabindex')).toBe('0')
})

it('keeps the forecast button visually steady and blocks forecast requests during manual seeks', async () => {
  const api = fixture()
  mockBrowserApi(api)
  wrapper = mount(App)
  await flushPromises()
  let finish!: () => void
  api.observations.mockImplementationOnce(() => new Promise(resolve => {
    finish = () => resolve([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 45 }])
  }))
  const button = (label: string) => wrapper!.findAll('button').find(item => item.text() === label)!
  await wrapper.get<HTMLInputElement>('#timeline').setValue(1)
  expect(button('Request forecast').element.disabled).toBe(true)
  expect(button('Request forecast').classes()).toContain('forecast-frame-pending')
  await button('Request forecast').trigger('click')
  await button('Entire network').trigger('click')
  expect(button('Request network forecast').element.disabled).toBe(true)
  expect(button('Request network forecast').classes()).toContain('forecast-frame-pending')
  await button('Request network forecast').trigger('click')
  expect(api.forecast).not.toHaveBeenCalled()
  expect(api.networkForecast).not.toHaveBeenCalled()
  finish()
  await flushPromises()
  expect(button('Request network forecast').element.disabled).toBe(false)
  expect(button('Request network forecast').classes()).not.toContain('forecast-frame-pending')
  await wrapper.get<HTMLInputElement>('#timeline').setValue(13)
  await flushPromises()
  expect(button('Request network forecast').element.disabled).toBe(true)
  expect(button('Request network forecast').classes()).not.toContain('forecast-frame-pending')
})

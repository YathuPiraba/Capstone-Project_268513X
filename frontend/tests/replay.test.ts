import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { defineComponent, h, onMounted } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createReplayApi, type Horizon, type ReplayApi } from '../src/api'
import { useReplay } from '../src/useReplay'
import App from '../src/App.vue'

vi.mock('../src/SpeedChart.vue', () => ({ __esModule: true, default: { render: () => null } }))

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
    forecast: vi.fn<ReplayApi['forecast']>().mockImplementation(async (_signal, origin, sensor, model, horizon) => ({
      sensor_id: sensor, model, horizon_minutes: horizon, origin_timestamp: origin,
      target_timestamp: tick(origin, horizon), prediction_mph: 42,
      actual_mph: 0, primary_nonzero_mask: false, finite_including_zero_mask: true,
    })),
    metrics: vi.fn<ReplayApi['metrics']>().mockResolvedValue({ metrics: [
      { model: 'dcrnn', model_label: 'DCGRU-64', horizon_minutes: 60,
        mask_policy: 'finite_nonzero_targets', mae_mph: 4, rmse_mph: 8, eligible_count: 10, excluded_count: 2 },
      { model: 'dcrnn', model_label: 'DCGRU-64', horizon_minutes: 15,
        mask_policy: 'all_finite_targets_including_zeros', mae_mph: 10, rmse_mph: 20, eligible_count: 12, excluded_count: 0 },
    ] }),
  }
  return mocks
}

let wrapper: VueWrapper | undefined

async function setup(api = fixture()) {
  let replay!: ReturnType<typeof useReplay>
  wrapper = mount(defineComponent({
    setup() {
      replay = useReplay(api)
      onMounted(replay.connect)
      return () => h('div')
    },
  }))
  await flushPromises()
  return { replay, api }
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
    replay.setStep(12)
    expect(replay.cursor.value).toBe('2012-06-27T23:50:00')
    await Promise.resolve()
    replay.togglePlayback()
    await vi.advanceTimersByTimeAsync(1000)
    expect(replay.cursor.value).toBe(end)
    expect(replay.playing.value).toBe(false)
    const calls = api.observations.mock.calls.length
    await vi.advanceTimersByTimeAsync(5000)
    expect(api.observations).toHaveBeenCalledTimes(calls)
    replay.setStep(2000)
    expect(replay.cursor.value).toBe(end)
  })

  it('keeps history visible while advancing, and clears it on rewind or sensor change', async () => {
    const { replay, api } = await setup()
    let finish!: (rows: Awaited<ReturnType<ReplayApi['observations']>>) => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    replay.setStep(1)
    expect(replay.historyRequest.loading.value).toBe(true)
    expect(replay.history.value[0].timestamp).toBe(start)
    finish([{ timestamp: lastOrigin, sensor_id: '773869', speed_mph: 45 }])
    await flushPromises()
    expect(replay.history.value[0].timestamp).toBe(lastOrigin)

    replay.setStep(0)
    expect(replay.history.value).toEqual([])
    await flushPromises()
    replay.sensor.value = '007'
    expect(replay.history.value).toEqual([])
    await flushPromises()
    expect(replay.history.value[0].sensor_id).toBe('007')
  })

  it('waits for observations before advancing playback again', async () => {
    const { replay, api } = await setup()
    vi.useFakeTimers()
    let finish!: () => void
    api.observations.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve([])
    }))
    replay.togglePlayback()
    await vi.advanceTimersByTimeAsync(5000)
    expect(replay.step.value).toBe(1)
    expect(api.observations).toHaveBeenCalledTimes(2)
    finish()
    await vi.advanceTimersByTimeAsync(1000)
    expect(replay.step.value).toBe(2)
  })

  it.each<Horizon>([15, 30, 60])('gates all case fields and rewinds at +%i minutes', async horizon => {
    const { replay, api } = await setup()
    replay.setStep(replay.lastStep.value)
    expect(replay.withinOrigins.value).toBe(false)
    replay.horizon.value = horizon
    await replay.requestForecast()
    expect(api.forecast).not.toHaveBeenCalled()
    replay.setStep(replay.finalOriginStep.value)
    expect(replay.cursor.value).toBe(lastOrigin)
    expect(replay.withinOrigins.value).toBe(true)
    await replay.requestForecast()
    expect(api.forecast).toHaveBeenCalledTimes(5)
    const targetStep = 1 + horizon / 5
    replay.setStep(targetStep - 1)
    expect(replay.active.value?.origin).toBe(lastOrigin)
    expect(replay.active.value?.target).toBe(tick(lastOrigin, horizon))
    for (const row of replay.cases.value) {
      expect(row).toMatchObject({ actual: null, error: null, primary: null, sensitivity: null, arrived: false })
    }
    replay.setStep(targetStep)
    expect(replay.active.value).toMatchObject({ actual: 0, error: 42, primary: false, sensitivity: true, arrived: true })
    expect(replay.withinOrigins.value).toBe(false)
    await replay.requestForecast()
    expect(api.forecast).toHaveBeenCalledTimes(5)
    replay.setStep(targetStep - 1)
    expect(replay.active.value).toMatchObject({ actual: null, error: null, arrived: false })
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
    expect(replay.active.value).toMatchObject({ target, actual: null })

    replay.setStep(12)
    await flushPromises()
    expect(replay.chartMarker.value).toMatchObject({ target, actual: null })
    replay.sensor.value = '007'
    await flushPromises()
    expect(replay.chartMarker.value).toBeUndefined()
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
    replay.setStep(1)
    await replay.requestForecast()
    expect(replay.history.value[0].speed_mph).toBeNull()
    replay.setStep(replay.lastStep.value)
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
    replay.setStep(1)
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


it('disables requests after the final origin and re-enables the button when jumping back', async () => {
  const api = fixture()
  vi.stubGlobal('fetch', vi.fn(async (...args: [URL, { signal: AbortSignal }]) => {
    const [url, { signal }] = args
    const params = url.searchParams
    const data = {
      '/api/health': () => api.health(signal),
      '/api/metadata': () => api.metadata(signal),
      '/api/metrics': () => api.metrics(signal),
      '/api/observations': () => api.observations(signal, params.get('timestamp')!, params.get('sensor_id')!),
    }[url.pathname]
    if (!data) throw new Error('Unexpected request: ' + url.pathname)
    return { ok: true, json: data }
  }))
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

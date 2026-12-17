import { computed, onScopeDispose, ref, watch } from 'vue'
import { createReplayApi, type Forecast, type Horizon, type Metadata, type Metric,
  type Model, type Observation, type Policy, type ReplayApi } from './api'

// UTC arithmetic preserves the naive dataset clock across local DST transitions.
const minutes = 60_000
const clock = (value: string) => Date.parse(value + 'Z')
const timestamp = (value: number) => new Date(value).toISOString().slice(0, 19)

function useRequest() {
  const loading = ref(false)
  const error = ref('')
  let current: AbortController | undefined

  function cancel() {
    current?.abort()
    current = undefined
    loading.value = false
  }

  async function run<T>(load: (signal: AbortSignal) => Promise<T>, accept: (value: T) => void) {
    cancel()
    const request = new AbortController()
    current = request
    loading.value = true
    error.value = ''
    try {
      const result = await load(request.signal)
      if (current === request) accept(result)
    } catch (cause) {
      if (current === request) error.value = cause instanceof Error ? cause.message : String(cause)
      request.abort()
    } finally {
      if (current === request) {
        current = undefined
        loading.value = false
      }
    }
  }

  onScopeDispose(cancel)
  return { loading, error, run, cancel }
}

export function useReplay(api: ReplayApi = createReplayApi()) {
  const startup = useRequest()
  const historyRequest = useRequest()
  const forecastRequest = useRequest()
  const metricsRequest = useRequest()
  const meta = ref<Metadata>()
  const sensor = ref('')
  const model = ref<Model>('dcrnn')
  const horizon = ref<Horizon>(60)
  const step = ref(0)
  const playbackSpeed = ref(1)
  const playing = ref(false)
  const history = ref<Observation[]>([])
  const pinned = ref<{ selectedModel: Model; forecasts: Forecast[] }>()
  const metrics = ref<Metric[]>([])
  const metricHorizon = ref<Horizon>(60)
  const policy = ref<Policy>('finite_nonzero_targets')
  const interval = computed(() => (meta.value?.cadence_minutes ?? 5) * minutes)
  const cursor = computed(() => meta.value
    ? timestamp(clock(meta.value.forecast_origins.start) + step.value * interval.value) : '')
  const lastStep = computed(() => meta.value
    ? (clock(meta.value.observations.end) - clock(meta.value.forecast_origins.start)) / interval.value : 0)
  const finalOriginStep = computed(() => meta.value
    ? (clock(meta.value.forecast_origins.end) - clock(meta.value.forecast_origins.start)) / interval.value : 0)
  const withinOrigins = computed(() => !!meta.value && cursor.value <= meta.value.forecast_origins.end)
  const models = computed(() => Object.entries(meta.value?.models ?? {}) as [Model, string][])
  const metricRows = computed(() => metrics.value.filter(row =>
    row.horizon_minutes === metricHorizon.value && row.mask_policy === policy.value))

  function loadHistory() {
    if (!sensor.value || !cursor.value) return
    const selected = sensor.value
    const time = cursor.value
    return historyRequest.run(signal => api.observations(signal, time, selected), rows => {
      history.value = rows
    })
  }

  function loadMetrics() {
    return metricsRequest.run(api.metrics, data => { metrics.value = data.metrics })
  }

  async function connect() {
    await startup.run(async signal => {
      await api.health(signal)
      return api.metadata(signal)
    }, data => {
      meta.value = data
      sensor.value = data.sensor_ids.includes('773869') ? '773869' : (data.sensor_ids[0] ?? '')
      void loadMetrics()
    })
  }

  function seek(index: number) {
    step.value = Math.max(0, Math.min(lastStep.value, Math.round(index)))
  }

  let timer: ReturnType<typeof setTimeout> | undefined
  function pause() {
    playing.value = false
    clearTimeout(timer)
  }

  function schedule() {
    clearTimeout(timer)
    if (!playing.value) return
    if (step.value === lastStep.value || historyRequest.error.value) {
      pause()
      return
    }
    if (!historyRequest.loading.value) {
      timer = setTimeout(() => seek(step.value + 1), 1000 / playbackSpeed.value)
    }
  }

  function togglePlayback() {
    if (playing.value) pause()
    else if (meta.value && step.value < lastStep.value && !historyRequest.error.value) {
      playing.value = true
      schedule()
    }
  }

  function setStep(index: number) {
    pause()
    seek(index)
  }

  watch([sensor, cursor], ([nextSensor, nextTime], [previousSensor, previousTime]) => {
    // Preserve the last observed chart while advancing. Rewinds and sensor
    // changes clear it to avoid showing future or unrelated readings.
    if (nextSensor !== previousSensor || nextTime < previousTime) history.value = []
    void loadHistory()
    schedule()
  }, { flush: 'sync' })
  watch([historyRequest.loading, playbackSpeed], schedule)
  watch([sensor, model, horizon], () => {
    forecastRequest.cancel()
    forecastRequest.error.value = ''
  }, { flush: 'sync' })
  onScopeDispose(pause)

  async function requestForecast() {
    if (!withinOrigins.value || !sensor.value) return
    const origin = cursor.value
    const selectedSensor = sensor.value
    const selectedModel = model.value
    const selectedHorizon = horizon.value
    await forecastRequest.run(signal => Promise.all(models.value.map(([key]) =>
      api.forecast(signal, origin, selectedSensor, key, selectedHorizon)
    )), forecasts => { pinned.value = { selectedModel, forecasts } })
  }

  // Expose only replay-visible values to the UI and chart.
  const cases = computed(() => pinned.value?.forecasts.map(row => {
    const arrived = cursor.value >= row.target_timestamp
    const actual = arrived ? row.actual_mph : null
    return {
      sensor: row.sensor_id, model: row.model, horizon: row.horizon_minutes,
      origin: row.origin_timestamp, target: row.target_timestamp, prediction: row.prediction_mph,
      arrived, actual, error: actual !== null && row.prediction_mph !== null
        ? Math.abs(actual - row.prediction_mph) : null,
      primary: arrived ? row.primary_nonzero_mask : null,
      sensitivity: arrived ? row.finite_including_zero_mask : null,
    }
  }) ?? [])
  const active = computed(() => cases.value.find(row => row.model === pinned.value?.selectedModel))
  const chartMarker = computed(() => {
    const forecast = active.value
    const first = history.value[0]
    const last = history.value.at(-1)
    if (!forecast || forecast.sensor !== sensor.value || !first || !last) return undefined

    // Only extend the displayed history by the pinned forecast's own horizon.
    const latestTarget = timestamp(clock(last.timestamp) + forecast.horizon * minutes)
    return forecast.target >= first.timestamp && forecast.target <= latestTarget
      ? forecast : undefined
  })

  return {
    startup, historyRequest, forecastRequest, metricsRequest, connect, loadHistory, loadMetrics,
    meta, sensor, model, horizon, step, cursor, lastStep, finalOriginStep, withinOrigins,
    playbackSpeed, playing, setStep, togglePlayback, history, models, requestForecast, cases, active, chartMarker,
    metricRows, metricHorizon, policy,
  }
}


import { computed, onScopeDispose, ref, shallowReactive, shallowRef, watch } from 'vue'
import { createReplayApi, type Forecast, type Horizon, type Metadata, type Metric,
  type Model, type Observation, type Policy, type ReplayApi } from './api'
import { type GeographicData, validateGeography, validateSnapshot } from './spatial'

// UTC arithmetic preserves the naive dataset clock across local DST transitions.
const minutes = 60_000
const clock = (value: string) => Date.parse(value + 'Z')
const timestamp = (value: number) => new Date(value).toISOString().slice(0, 19)

export function useRequest() {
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
  const geographyRequest = useRequest()
  const networkRequest = useRequest()
  const previousNetworkRequest = useRequest()
  const meta = ref<Metadata>()
  const sensor = ref('')
  const model = ref<Model>('dcrnn')
  const horizon = ref<Horizon>(60)
  const step = ref(0)
  const requestedStep = ref(0)
  const playbackSpeed = ref(1)
  const playing = ref(false)
  const history = ref<Observation[]>([])
  const geography = shallowRef<GeographicData>()
  const network = shallowRef<{ timestamp: string; rows: Observation[] }>()
  const recentSnapshots = shallowReactive(new Map<string, Observation[]>())
  const pinned = ref<{ selectedModel: Model; forecasts: Forecast[] }>()
  const metrics = ref<Metric[]>([])
  const metricHorizon = ref<Horizon>(60)
  const policy = ref<Policy>('finite_nonzero_targets')
  const interval = computed(() => (meta.value?.cadence_minutes ?? 5) * minutes)
  const timeAt = (index: number) => meta.value
    ? timestamp(clock(meta.value.forecast_origins.start) + index * interval.value) : ''
  const cursor = computed(() => timeAt(step.value))
  const requestedCursor = computed(() => timeAt(requestedStep.value))
  const seeking = computed(() => requestedStep.value !== step.value)
  const lastStep = computed(() => meta.value
    ? (clock(meta.value.observations.end) - clock(meta.value.forecast_origins.start)) / interval.value : 0)
  const finalOriginStep = computed(() => meta.value
    ? (clock(meta.value.forecast_origins.end) - clock(meta.value.forecast_origins.start)) / interval.value : 0)
  const withinOrigins = computed(() => !!meta.value && cursor.value <= meta.value.forecast_origins.end)
  // During automatic playback the displayed, committed frame is a valid forecast origin.
  const canRequestForecast = computed(() => withinOrigins.value && (!seeking.value || playing.value))
  const models = computed(() => Object.entries(meta.value?.models ?? {}) as [Model, string][])
  const metricRows = computed(() => metrics.value.filter(row =>
    row.horizon_minutes === metricHorizon.value && row.mask_policy === policy.value))
  // The committed cursor advances only when the network and sensor history are ready.
  const visibleNetwork = computed(() => network.value && network.value.timestamp === cursor.value
    ? network.value : undefined)
  const networkRows = computed(() => visibleNetwork.value?.rows ?? [])
  const networkTimestamp = computed(() => visibleNetwork.value?.timestamp ?? '')
  const previousNetworkTime = computed(() => {
    if (!networkTimestamp.value || !meta.value) return ''
    const time = timestamp(clock(networkTimestamp.value) - interval.value)
    return time >= meta.value.observations.start ? time : ''
  })
  const previousNetworkRows = computed(() => recentSnapshots.get(previousNetworkTime.value) ?? [])

  function loadGeography() {
    if (!meta.value || geography.value || geographyRequest.loading.value) return
    const ids = meta.value.sensor_ids
    return geographyRequest.run(async signal => {
      const [metadata, roads] = await Promise.all([api.spatialMetadata(signal), api.spatialRoads(signal)])
      return validateGeography(metadata, roads, ids)
    }, data => { geography.value = data })
  }

  async function fetchNetwork(signal: AbortSignal, time: string, ids: string[]) {
    return recentSnapshots.get(time) ?? validateSnapshot(await api.networkObservations(signal, time), ids, time)
  }

  function cacheNetwork(time: string, rows: Observation[]) {
    recentSnapshots.set(time, rows)
    if (recentSnapshots.size > 24) {
      const oldest = recentSnapshots.keys().next().value
      if (oldest !== undefined) recentSnapshots.delete(oldest)
    }
  }

  function rememberNetwork(time: string, rows: Observation[]) {
    cacheNetwork(time, rows)
    network.value = { timestamp: time, rows }
  }

  function loadPreviousNetwork() {
    const time = previousNetworkTime.value
    if (!meta.value || !time || recentSnapshots.has(time)) {
      previousNetworkRequest.cancel()
      previousNetworkRequest.error.value = ''
      return
    }
    const ids = meta.value.sensor_ids
    return previousNetworkRequest.run(signal => fetchNetwork(signal, time, ids), rows => cacheNetwork(time, rows))
  }

  function loadNetwork(): Promise<void> | undefined {
    if (!meta.value || !cursor.value) return
    if (seeking.value) return seek(requestedStep.value)
    const ids = meta.value.sensor_ids
    const time = cursor.value
    return networkRequest.run(signal => fetchNetwork(signal, time, ids), rows => rememberNetwork(time, rows))
  }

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
      void loadGeography()
    })
  }

  function seek(index: number): Promise<void> | undefined {
    const target = Math.max(0, Math.min(lastStep.value, Math.round(index)))
    requestedStep.value = target
    if (target === step.value) {
      networkRequest.cancel()
      networkRequest.error.value = ''
      if (!networkRows.value.length) return loadNetwork()
      schedule()
      return
    }
    if (!meta.value || !sensor.value) return
    const time = timeAt(target)
    const ids = meta.value.sensor_ids
    const selected = sensor.value
    return networkRequest.run(async signal => {
      const [rows, recentHistory] = await Promise.all([
        fetchNetwork(signal, time, ids),
        api.observations(signal, time, selected),
      ])
      if (!recentHistory.length || recentHistory.some(row => row.sensor_id !== selected || row.timestamp > time)
          || recentHistory.at(-1)?.timestamp !== time) {
        throw new Error('Sensor history does not match the requested replay time.')
      }
      return { rows, recentHistory }
    }, ({ rows, recentHistory }) => {
      // Commit the complete verified frame together; obsolete requests cannot reach this callback.
      historyRequest.cancel()
      historyRequest.error.value = ''
      rememberNetwork(time, rows)
      history.value = recentHistory
      step.value = target
    })
  }

  let timer: ReturnType<typeof setTimeout> | undefined
  function pause() {
    playing.value = false
    clearTimeout(timer)
  }

  function schedule() {
    clearTimeout(timer)
    if (!playing.value) return
    if (step.value === lastStep.value || historyRequest.error.value || networkRequest.error.value) {
      pause()
      return
    }
    if (!seeking.value && !historyRequest.loading.value && !networkRequest.loading.value) {
      timer = setTimeout(() => seek(step.value + 1), 1000 / playbackSpeed.value)
    }
  }

  function togglePlayback() {
    if (playing.value) pause()
    else if (meta.value && step.value < lastStep.value && !historyRequest.error.value && !networkRequest.error.value) {
      playing.value = true
      schedule()
    }
  }

  function setStep(index: number) {
    pause()
    return seek(index)
  }

  watch(sensor, () => {
    // Never show history for an unrelated sensor. Restart any in-flight seek for the new selection.
    history.value = []
    void loadHistory()
    if (seeking.value) void seek(requestedStep.value)
    schedule()
  }, { flush: 'sync' })
  watch(meta, () => { void loadNetwork() }, { flush: 'sync' })
  watch([historyRequest.loading, networkRequest.loading, playbackSpeed], schedule)
  watch([sensor, model, horizon], () => {
    forecastRequest.cancel()
    forecastRequest.error.value = ''
  }, { flush: 'sync' })
  onScopeDispose(pause)

  async function requestForecast() {
    if (!canRequestForecast.value || !sensor.value) return
    const origin = cursor.value
    const selectedSensor = sensor.value
    const selectedModel = model.value
    const selectedHorizon = horizon.value
    await forecastRequest.run(signal => Promise.all(models.value.map(([key]) =>
      api.forecast(signal, origin, selectedSensor, key, selectedHorizon)
    )), forecasts => { pinned.value = { selectedModel, forecasts } })
  }

  function clearForecast() {
    forecastRequest.cancel()
    forecastRequest.error.value = ''
    pinned.value = undefined
  }

  // Expose only replay-visible values to the UI and chart.
  const cases = computed(() => pinned.value?.forecasts.filter(row =>
    cursor.value >= row.origin_timestamp && requestedCursor.value >= row.origin_timestamp).map(row => {
    const arrived = cursor.value >= row.target_timestamp && requestedCursor.value >= row.target_timestamp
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
  const hasSensorPin = computed(() => !!pinned.value)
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
    geographyRequest, networkRequest, previousNetworkRequest, geography, networkRows, networkTimestamp, loadGeography, loadNetwork, loadPreviousNetwork,
    meta, sensor, model, horizon, step, requestedStep, cursor, requestedCursor, seeking, lastStep, finalOriginStep, withinOrigins, canRequestForecast,
    playbackSpeed, playing, setStep, togglePlayback, history, models, requestForecast, clearForecast, hasSensorPin, cases, active, chartMarker,
    metrics, metricRows, metricHorizon, policy, previousNetworkRows,
  }
}


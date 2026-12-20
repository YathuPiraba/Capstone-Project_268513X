import { computed, ref, shallowRef, watch } from 'vue'
import type { NetworkForecast, Observation, Policy, ReplayApi } from './api'
import { useRequest, type useReplay } from './useReplay'
import { evaluateNetwork, summarizePredictions, type MapMode, type MapReading, validateNetworkForecast } from './networkForecast'
import { validateSnapshot } from './spatial'

export function useNetworkForecast(api: ReplayApi, replay: ReturnType<typeof useReplay>) {
  const request = useRequest()
  const targetRequest = useRequest()
  const pin = shallowRef<NetworkForecast>()
  const target = shallowRef<{ pin: NetworkForecast; rows: Observation[] }>()
  const mode = ref<MapMode>('observed')
  const evaluationPolicy = ref<Policy>('finite_nonzero_targets')
  // A requested rewind hides pending or cached information immediately. A requested
  // forward seek must finish before any newly reached forecast data can be revealed.
  const visibleTime = computed(() => replay.requestedCursor.value < replay.cursor.value
    ? replay.requestedCursor.value : replay.cursor.value)
  const visiblePin = computed(() => pin.value && visibleTime.value >= pin.value.origin_timestamp ? pin.value : undefined)
  const reachedPin = computed(() => visiblePin.value && visibleTime.value >= visiblePin.value.target_timestamp
    ? visiblePin.value : undefined)
  const targetRows = computed(() => reachedPin.value && target.value?.pin === reachedPin.value ? target.value.rows : undefined)
  const evaluation = computed(() => reachedPin.value && targetRows.value
    ? evaluateNetwork(reachedPin.value, targetRows.value, evaluationPolicy.value) : undefined)
  const predictionSummary = computed(() => summarizePredictions(visiblePin.value))

  function modeAvailable(candidate: MapMode) {
    if (candidate === 'observed') return true
    if (candidate === 'predicted') return !!visiblePin.value
    return !!targetRows.value
  }

  const displayedRows = computed<MapReading[]>(() => {
    if (mode.value === 'predicted' && visiblePin.value) {
      return visiblePin.value.forecasts.map(row => ({ sensor_id: row.sensor_id, value: row.prediction_mph }))
    }
    if (mode.value === 'actual' && targetRows.value) {
      return targetRows.value.map(row => ({ sensor_id: row.sensor_id, value: row.speed_mph }))
    }
    if (mode.value === 'error' && evaluation.value) {
      return evaluation.value.rows.map(row => ({ sensor_id: row.sensor_id, value: row.error, excluded: row.excluded }))
    }
    return replay.networkRows.value.map(row => ({ sensor_id: row.sensor_id, value: row.speed_mph }))
  })
  const displayedTime = computed(() => mode.value !== 'observed' && modeAvailable(mode.value)
    ? visiblePin.value?.target_timestamp ?? '' : replay.networkTimestamp.value)
  const selectedPrediction = computed(() => visiblePin.value?.forecasts.find(row => row.sensor_id === replay.sensor.value))
  const selectedEvaluation = computed(() => evaluation.value?.rows.find(row => row.sensor_id === replay.sensor.value))

  function loadTarget() {
    const current = reachedPin.value
    if (!current || target.value?.pin === current || targetRequest.loading.value) return
    const ids = current.forecasts.map(row => row.sensor_id)
    const time = current.target_timestamp
    return targetRequest.run(async signal => {
      // Reuse the already verified replay snapshot when the cursor is exactly at the target.
      const rows = replay.networkTimestamp.value === time ? replay.networkRows.value
        : await api.networkObservations(signal, time)
      return validateSnapshot(rows, ids, time)
    }, rows => { target.value = { pin: current, rows } })
  }

  function clearPin() {
    request.cancel()
    request.error.value = ''
    targetRequest.cancel()
    targetRequest.error.value = ''
    target.value = undefined
    pin.value = undefined
    mode.value = 'observed'
  }

  function requestPin() {
    if (!replay.meta.value || replay.seeking.value || !replay.withinOrigins.value) return
    const { sensor_ids: ids } = replay.meta.value
    const origin = replay.cursor.value
    const model = replay.model.value
    const horizon = replay.horizon.value
    return request.run(async signal => validateNetworkForecast(await api.networkForecast(signal, origin, model, horizon),
      ids, origin, model, horizon), response => {
      targetRequest.cancel()
      targetRequest.error.value = ''
      target.value = undefined
      pin.value = response
      mode.value = visiblePin.value ? 'predicted' : 'observed'
    })
  }

  watch([replay.model, replay.horizon], () => { request.cancel(); request.error.value = '' }, { flush: 'sync' })
  watch(reachedPin, current => {
    targetRequest.cancel()
    targetRequest.error.value = ''
    if (current && target.value?.pin !== current) void loadTarget()
  })
  watch([visiblePin, targetRows], () => {
    if (!modeAvailable(mode.value)) mode.value = 'observed'
  }, { flush: 'sync' })

  return { request, targetRequest, requestPin, clearPin, loadTarget,
    mode, modeAvailable, visiblePin, reachedPin, targetRows, evaluation, evaluationPolicy,
    predictionSummary, selectedPrediction, selectedEvaluation, displayedRows, displayedTime }
}

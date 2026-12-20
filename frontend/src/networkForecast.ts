import type { Horizon, Model, NetworkForecast, Observation, Policy } from './api'

export type MapMode = 'observed' | 'predicted' | 'actual' | 'error'
export interface MapReading {
  sensor_id: string
  value: number | null
  excluded?: boolean
}

export const mapModes: { key: MapMode; label: string }[] = [
  { key: 'observed', label: 'Observed' }, { key: 'predicted', label: 'Predicted' },
  { key: 'actual', label: 'Target actual' }, { key: 'error', label: 'Absolute error' },
]

export function validateNetworkForecast(pin: NetworkForecast, ids: string[], origin: string, model: Model, horizon: Horizon) {
  const target = new Date(Date.parse(origin + 'Z') + horizon * 60_000).toISOString().slice(0, 19)
  if (pin.origin_timestamp !== origin || pin.target_timestamp !== target || pin.model !== model ||
      pin.horizon_minutes !== horizon || !Array.isArray(pin.forecasts) || pin.forecasts.length !== ids.length ||
      pin.forecasts.some((row, index) => row.sensor_id !== ids[index] ||
        (row.prediction_mph !== null && !Number.isFinite(row.prediction_mph)))) {
    throw new Error('Network forecast does not match the requested model, time, horizon or canonical sensor order.')
  }
  return pin
}

export function evaluateNetwork(pin: NetworkForecast, actuals: Observation[], policy: Policy) {
  const rows = pin.forecasts.map((prediction, index) => {
    const actual = actuals[index].speed_mph
    const finite = actual !== null && Number.isFinite(actual)
    const eligible = finite && (policy === 'all_finite_targets_including_zeros' || actual !== 0)
    const error = eligible && actual !== null && prediction.prediction_mph !== null
      ? Math.abs(prediction.prediction_mph - actual) : null
    return { sensor_id: prediction.sensor_id, prediction: prediction.prediction_mph, actual, eligible,
      excluded: finite && !eligible, unavailable: !finite, error }
  })
  const errors = rows.flatMap(row => row.error === null ? [] : [row.error])
  const eligible = rows.filter(row => row.eligible).length
  return { rows, eligible, excluded: rows.length - eligible, evaluated: errors.length,
    mae: errors.length ? errors.reduce((sum, error) => sum + error, 0) / errors.length : null,
    rmse: errors.length ? Math.sqrt(errors.reduce((sum, error) => sum + error ** 2, 0) / errors.length) : null }
}

export function summarizePredictions(pin: NetworkForecast | undefined) {
  const values = pin?.forecasts.flatMap(row => row.prediction_mph === null ? [] : [row.prediction_mph]) ?? []
  return { count: values.length, mean: values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null,
    negative: values.filter(value => value < 0).length, zero: values.filter(value => value === 0).length,
    above70: values.filter(value => value > 70).length, higher: values.filter(value => value >= 40 && value <= 70).length,
    moderate: values.filter(value => value >= 20 && value < 40).length, lower: values.filter(value => value > 0 && value < 20).length }
}

import { describe, expect, it, vi } from 'vitest'
import { createReplayApi, type Horizon, type Model, type NetworkForecast } from '../src/api'
import { evaluateNetwork, summarizePredictions, validateNetworkForecast } from '../src/networkForecast'
import { mapCategory } from '../src/spatial'

const origin = '2012-06-27T22:55:00'
const ids = ['007', '008', '009', '010']
const models: Model[] = ['persistence', 'historical_average', 'xgboost', 'gru', 'dcrnn']
const horizons: Horizon[] = [15, 30, 60]
function pin(model: Model = 'dcrnn', horizon: Horizon = 60): NetworkForecast {
  return { model, horizon_minutes: horizon, origin_timestamp: origin,
    target_timestamp: new Date(Date.parse(origin + 'Z') + horizon * 60_000).toISOString().slice(0, 19),
    forecasts: ids.map((sensor_id, index) => ({ sensor_id, prediction_mph: [0, -14.014575958251953, 99.21343994140625, null][index] })) }
}

describe('network forecast contract and evaluation', () => {
  it('uses the same exact origin and model identifiers at all three final-origin horizons', () => {
    for (const model of models) for (const horizon of horizons) {
      const response = pin(model, horizon)
      expect(validateNetworkForecast(response, ids, origin, model, horizon)).toBe(response)
    }
    expect(pin().target_timestamp).toBe('2012-06-27T23:55:00')
    const overnight = { ...pin(), origin_timestamp: '2012-06-04T23:50:00', target_timestamp: '2012-06-05T00:50:00' }
    expect(validateNetworkForecast(overnight, ids, overnight.origin_timestamp, 'dcrnn', 60)).toBe(overnight)
    expect(() => validateNetworkForecast({ ...pin(), target_timestamp: origin }, ids, origin, 'dcrnn', 60)).toThrow('requested')
    expect(() => validateNetworkForecast({ ...pin(), forecasts: pin().forecasts.slice(1) }, ids, origin, 'dcrnn', 60)).toThrow('canonical')
    expect(() => validateNetworkForecast({ ...pin(), forecasts: [...pin().forecasts].reverse() }, ids, origin, 'dcrnn', 60)).toThrow('canonical')
    expect(() => validateNetworkForecast({ ...pin(), model: 'gru' }, ids, origin, 'dcrnn', 60)).toThrow('requested')
  })

  it('requests the network endpoint without a sensor selector or future target fields', async () => {
    const request = vi.fn().mockResolvedValue({ ok: true, json: async () => pin() })
    vi.stubGlobal('fetch', request)
    try {
      const signal = new AbortController().signal
      const api = createReplayApi('http://127.0.0.1:8000/api')
      expect(await api.networkForecast(signal, origin, 'dcrnn', 60)).toEqual(pin())
      const [url, options] = request.mock.calls[0]
      expect(url.pathname).toBe('/api/forecasts/network')
      expect(Object.fromEntries(url.searchParams)).toEqual({ origin_timestamp: origin, model: 'dcrnn', horizon_minutes: '60' })
      expect(options.signal).toBe(signal)
    } finally { vi.unstubAllGlobals() }
  })

  it('preserves genuine out-of-range predictions and applies finite target policies independently', () => {
    const forecast = pin()
    const actuals = ids.map((sensor_id, index) => ({ sensor_id, timestamp: forecast.target_timestamp,
      speed_mph: [0, 20, 70, null][index] }))
    const primary = evaluateNetwork(forecast, actuals, 'finite_nonzero_targets')
    const errors = [Math.abs(-14.014575958251953 - 20), Math.abs(99.21343994140625 - 70)]
    expect(primary).toMatchObject({ eligible: 2, excluded: 2, evaluated: 2 })
    expect(primary.rows[0]).toMatchObject({ actual: 0, eligible: false, excluded: true, error: null })
    expect(primary.rows[3]).toMatchObject({ actual: null, eligible: false, unavailable: true, error: null })
    expect(primary.mae).toBeCloseTo((errors[0] + errors[1]) / 2, 10)
    expect(primary.rmse).toBeCloseTo(Math.hypot(...errors) / Math.sqrt(2), 10)
    const sensitivity = evaluateNetwork(forecast, actuals, 'all_finite_targets_including_zeros')
    expect(sensitivity.rows[0]).toMatchObject({ eligible: true, error: 0 })
    expect(sensitivity.mae).toBeCloseTo((errors[0] + errors[1]) / 3, 10)
    expect(sensitivity.rmse).toBeCloseTo(Math.hypot(...errors) / Math.sqrt(3), 10)
    expect(summarizePredictions(forecast)).toMatchObject({ count: 3, negative: 1, above70: 1, zero: 1 })
  })

  it('reports unavailable error summaries for zero eligible targets', () => {
    const forecast = pin()
    const actuals = ids.map(sensor_id => ({ sensor_id, timestamp: forecast.target_timestamp, speed_mph: 0 }))
    expect(evaluateNetwork(forecast, actuals, 'finite_nonzero_targets')).toMatchObject({ eligible: 0, excluded: 4, mae: null, rmse: null })
    expect(evaluateNetwork(forecast, actuals, 'all_finite_targets_including_zeros')).toMatchObject({ eligible: 4, evaluated: 3 })
  })

  it('distinguishes observed, predicted, error, excluded and unavailable categories', () => {
    expect(mapCategory('observed', 0).key).toBe('zero')
    expect(mapCategory('actual', 0).symbol).toBe('diamond')
    expect(mapCategory('predicted', 0).key).toBe('predicted-zero')
    expect(mapCategory('predicted', -14).key).toBe('negative')
    expect(mapCategory('predicted', 99).key).toBe('above70')
    expect(mapCategory('error', 0).key).toBe('error-low')
    expect(mapCategory('error', 2).key).toBe('error-mid')
    expect(mapCategory('error', 5).key).toBe('error-high')
    expect(mapCategory('error', 10).key).toBe('error-largest')
    expect(mapCategory('error', null, true).key).toBe('excluded')
    expect(mapCategory('error', null, false).key).toBe('missing')
  })
})

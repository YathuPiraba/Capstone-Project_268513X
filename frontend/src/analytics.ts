import type { Metric, Policy, SensorGraph } from './api'

export type MetricKey = 'mae_mph' | 'rmse_mph'
export const horizons = [15, 30, 60] as const

export function lowestError(rows: Metric[], key: MetricKey) {
  const available = rows.filter(row => row[key] !== null)
  const minimum = Math.min(...available.map(row => row[key]!))
  return available.filter(row => row[key] === minimum).map(row => row.model)
}

export function spatialComparison(metrics: Metric[], policy: Policy) {
  const rows = horizons.flatMap(horizon => {
    const gru = metrics.find(row => row.horizon_minutes === horizon && row.mask_policy === policy && row.model === 'gru')?.mae_mph
    const dcgru = metrics.find(row => row.horizon_minutes === horizon && row.mask_policy === policy && row.model === 'dcrnn')?.mae_mph
    if (gru == null || dcgru == null) return []
    return [{ horizon, gru, dcgru, difference: gru - dcgru, improvement: gru === 0 ? null : (gru - dcgru) / gru * 100 }]
  })
  const aggregate = rows.length === horizons.length ? {
    gru: rows.reduce((sum, row) => sum + row.gru, 0) / rows.length,
    dcgru: rows.reduce((sum, row) => sum + row.dcgru, 0) / rows.length,
  } : undefined
  const improvement = aggregate && aggregate.gru !== 0 ? (aggregate.gru - aggregate.dcgru) / aggregate.gru * 100 : null
  return { rows, aggregate, improvement }
}

export function validateGraph(graph: SensorGraph, ids: string[]) {
  const known = new Set(ids)
  const edges = new Set<string>()
  if (graph.sensor_ids.length !== ids.length || graph.sensor_ids.some((id, i) => id !== ids[i])) {
    throw new Error('Graph sensor order disagrees with replay metadata.')
  }
  for (const edge of graph.edges) {
    const key = `${edge.source}:${edge.target}`
    if (!known.has(edge.source) || !known.has(edge.target) || edges.has(key) ||
      !Number.isFinite(edge.weight) || edge.weight <= 0 || edge.weight > 1) {
      throw new Error('Invalid or duplicate weighted sensor connection.')
    }
    edges.add(key)
  }
  const selfLoops = graph.edges.filter(edge => edge.source === edge.target).length
  if (graph.edge_count !== edges.size || graph.self_loop_count !== selfLoops ||
    graph.non_self_edge_count !== edges.size - selfLoops) throw new Error('Graph edge counts disagree.')
  return graph
}

export function neighbors(graph: SensorGraph, sensor: string) {
  return {
    incoming: graph.edges.filter(edge => edge.target === sensor && edge.source !== sensor),
    outgoing: graph.edges.filter(edge => edge.source === sensor && edge.target !== sensor),
  }
}

// @vitest-environment node
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { lowestError, neighbors, spatialComparison, validateGraph } from '../src/analytics'
import type { Metric, SensorGraph } from '../src/api'

const metrics = JSON.parse(readFileSync(new URL('../../results/task08_comparison/overall_metrics.json', import.meta.url), 'utf8')).metrics as Metric[]

describe('published analytical results', () => {
  it('covers all five models, three horizons and both evaluation policies', () => {
    expect(metrics).toHaveLength(30)
    expect(new Set(metrics.map(row => `${row.model}-${row.horizon_minutes}-${row.mask_policy}`)).size).toBe(30)
    const primary = spatialComparison(metrics, 'finite_nonzero_targets')
    expect(primary.rows.map(row => row.improvement?.toFixed(2))).toEqual(['-0.44','3.77','4.15'])
    expect(primary.improvement?.toFixed(2)).toBe('2.73')
    for (const horizon of [15,30,60]) {
      const sensitivity = metrics.filter(row => row.horizon_minutes === horizon && row.mask_policy === 'all_finite_targets_including_zeros')
      expect(lowestError(sensitivity,'mae_mph')).toEqual(['persistence'])
    }
  })

  it('recognizes all exact ties and excludes unavailable metrics', () => {
    const rows = metrics.slice(0,3).map((row,index)=>({...row, model: (['gru','dcrnn','xgboost'] as const)[index], mae_mph:index===2?null:2}))
    expect(lowestError(rows,'mae_mph')).toEqual(['gru','dcrnn'])
  })
})

it('keeps incoming and outgoing weighted connections distinct and excludes self-loops', () => {
  const graph: SensorGraph = {sensor_ids:['a','b','c'],adjacency_sha256:'fixture',edge_count:4,non_self_edge_count:2,self_loop_count:2,density_including_self:4/9,density_excluding_self:2/6,zero_non_self_in_degree:1,zero_non_self_out_degree:1,edges:[{source:'a',target:'a',weight:1},{source:'b',target:'b',weight:1},{source:'a',target:'b',weight:0.4},{source:'c',target:'a',weight:0.7}]}
  expect(validateGraph(graph,['a','b','c'])).toBe(graph)
  expect(neighbors(graph,'a')).toEqual({incoming:[{source:'c',target:'a',weight:0.7}],outgoing:[{source:'a',target:'b',weight:0.4}]})
  expect(()=>validateGraph(graph,['b','a','c'])).toThrow('order')
  expect(()=>validateGraph({...graph,edges:[...graph.edges,graph.edges[0]]},graph.sensor_ids)).toThrow('duplicate')
})

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { init, use, type ECharts } from 'echarts/core'
import { LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { Observation } from './api'

use([LineChart, ScatterChart, GridComponent, TooltipComponent, CanvasRenderer])

const props = defineProps<{
  history: Observation[]
  marker?: { target: string; prediction: number | null; actual: number | null }
}>()
const element = ref<HTMLDivElement>()
let chart: ECharts | undefined
let observer: ResizeObserver | undefined

function draw() {
  const time = (value: string) => Date.parse(value + 'Z')
  const marker = props.marker
  const target = marker ? time(marker.target) : 0
  const first = props.history[0]
  const last = props.history.at(-1)
  const min = first ? time(first.timestamp) : undefined
  const max = last ? Math.max(time(last.timestamp), marker ? target : -Infinity) : undefined
  const crossesMidnight = min !== undefined && max !== undefined
    && new Date(min).toISOString().slice(0, 10) !== new Date(max).toISOString().slice(0, 10)
  const displayedSpeeds = [...props.history.map(row => row.speed_mph), marker?.prediction, marker?.actual]
    .filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
  const speedMin = Math.floor(Math.min(0, ...displayedSpeeds) / 10) * 10
  const speedMax = Math.ceil(Math.max(70, ...displayedSpeeds) / 10) * 10
  chart?.dispatchAction({ type: 'hideTip' })
  chart?.setOption({
    useUTC: true,
    animation: false,
    color: ['#2dd4bf', '#8fc8ff', '#f6ca79'],
    textStyle: { color: '#a8b8cd' },
    grid: { left: 53, right: 24, bottom: 32, top: 20 },
    tooltip: {
      trigger: 'item',
      axisPointer: { type: 'none' },
      backgroundColor: '#121e31',
      borderColor: '#334964',
      textStyle: { color: '#edf4ff' },
      valueFormatter: (value: unknown) => typeof value === 'number' ? value.toFixed(2) + ' mph' : 'Missing',
    },
    xAxis: {
      type: 'time',
      show: !!first,
      min: min !== undefined && min === max ? min - 5 * 60_000 : min,
      max,
      minInterval: 5 * 60_000,
      axisLabel: {
        color: '#a8b8cd',
        hideOverlap: true,
        formatter: (value: number) => {
          const iso = new Date(value).toISOString()
          return crossesMidnight ? iso.slice(5, 16).replace('T', ' ') : iso.slice(11, 16)
        },
      },
      axisLine: { lineStyle: { color: '#33435a' } },
    },
    yAxis: {
      type: 'value',
      name: 'mph',
      nameGap: 7,
      min: speedMin,
      max: speedMax,
      axisLabel: { color: '#a8b8cd' },
      splitLine: { lineStyle: { color: '#23334b' } },
    },
    series: [
      { name: 'Observed speed', type: 'line', showSymbol: true, symbolSize: 5, connectNulls: false,
        data: props.history.map(row => [time(row.timestamp), row.speed_mph]) },
      { name: 'Pinned forecast', type: 'scatter', symbol: 'emptyDiamond', symbolSize: 14,
        data: marker && marker.prediction !== null ? [[target, marker.prediction]] : [] },
      { name: 'Target observation', type: 'scatter', symbol: 'triangle', symbolSize: 12,
        data: marker && marker.actual !== null ? [[target, marker.actual]] : [] },
    ],
  }, { notMerge: true })
}

onMounted(() => {
  if (!element.value) return
  const resize = () => {
    if (!element.value?.clientWidth || !element.value.clientHeight) return
    if (chart) chart.resize()
    else { chart = init(element.value); draw() }
  }
  observer = new ResizeObserver(resize)
  observer.observe(element.value)
  resize()
})
watch(() => [props.history, props.marker], draw)
onBeforeUnmount(() => {
  observer?.disconnect()
  chart?.dispose()
})
</script>

<template>
  <div class="relative mt-2 min-h-[270px] w-full min-w-0 grow">
    <div ref="element" class="absolute inset-0" role="img"
      aria-label="Speed chart showing observed history and available forecast and target markers in miles per hour"></div>
  </div>
</template>

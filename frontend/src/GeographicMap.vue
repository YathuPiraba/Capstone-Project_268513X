<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Minus, Plus, RotateCcw } from 'lucide-vue-next'
import { init, registerMap, use, type ECharts } from 'echarts/core'
import { ScatterChart } from 'echarts/charts'
import { GeoComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { Observation } from './api'
import { type GeographicData, projectGeography, speedCategory, speedCategories, speedMarkerSize } from './spatial'

use([ScatterChart, GeoComponent, TooltipComponent, CanvasRenderer])

const props = defineProps<{
  geography: GeographicData
  observations: Observation[]
  selected: string
  timestamp: string
}>()
const emit = defineEmits<{ 'select-sensor': [id: string] }>()
const element = ref<HTMLDivElement>()
const projection = projectGeography(props.geography)
const mapName = `metr-la-${props.geography.metadata.provenance.roads.sha256}`
const geoId = 'highway-geography'
const seriesId = 'observed-sensors'
let chart: ECharts | undefined
let resizeObserver: ResizeObserver | undefined
let renderedTimestamp = ''

const sensors = props.geography.metadata.sensors.map(sensor => ({
  id: sensor.sensor_id, point: projection.project(sensor.longitude, sensor.latitude),
}))

function markerData() {
  const values = new Map(props.observations.map(row => [row.sensor_id, row.speed_mph]))
  return sensors.map(sensor => {
    const speed = values.get(sensor.id) ?? null
    const category = speedCategory(speed)
    const selected = sensor.id === props.selected
    return {
      id: sensor.id, name: sensor.id, value: sensor.point, speed_mph: speed,
      symbol: category.symbol, symbolSize: selected ? 13 : speedMarkerSize(speed),
      itemStyle: { color: category.color, opacity: 1, borderColor: selected ? '#effaff' : '#0a1424',
        borderWidth: selected ? 2.4 : 0.8 },
    }
  })
}

function updateMarkers() {
  chart?.dispatchAction({ type: 'hideTip' })
  // The registered SVG road graphic and geo camera are reused by ECharts.
  const advancing = !!renderedTimestamp && props.timestamp > renderedTimestamp
  chart?.setOption({ series: [{ id: seriesId, animation: advancing, data: markerData() }] })
  renderedTimestamp = props.timestamp
}

function zoom(factor: number) {
  if (!chart) return
  chart.dispatchAction({ type: 'geoRoam', geoId, zoom: factor,
    originX: chart.getWidth() / 2, originY: chart.getHeight() / 2 })
}

function resetView() {
  chart?.setOption({ geo: { id: geoId, zoom: 1, center: null } })
}

function fittedMapSize() {
  if (!chart) return 0
  const width = chart.getWidth()
  const height = chart.getHeight()
  return Math.min(width, height * projection.aspectRatio) * 0.94
}

onMounted(() => {
  if (!element.value) return
  registerMap(mapName, { svg: projection.svg })
  chart = init(element.value)
  renderedTimestamp = props.timestamp
  chart.setOption({
    animation: false,
    tooltip: {
      trigger: 'item', renderMode: 'richText', confine: true,
      backgroundColor: '#152238', borderColor: '#425873', textStyle: { color: '#edf4ff' },
      formatter: (params: unknown) => {
        const { name, data } = params as { name: string; data: { speed_mph: number | null } }
        const speed = data.speed_mph
        return `Sensor ${name}\n${speed === null ? 'Unavailable' : `${speed.toFixed(2)} mph`}\n${speedCategory(speed).description}\n${props.timestamp.replace('T', ' ')}`
      },
    },
    geo: {
      id: geoId, map: mapName, roam: true, silent: true,
      layoutCenter: ['50%', '50%'], layoutSize: fittedMapSize(), aspectScale: 1,
      zoom: 1, scaleLimit: { min: 0.75, max: 12 },
      emphasis: { disabled: true }, selectedMode: false,
    },
    series: [{ id: seriesId, name: 'Observed sensors', type: 'scatter', coordinateSystem: 'geo',
      z: 5, cursor: 'pointer', data: markerData(), animation: false,
      animationDuration: 0, animationDurationUpdate: 150, animationEasingUpdate: 'linear',
      emphasis: { scale: true, focus: 'none' } }],
  })
  chart.on('click', { seriesId }, event => {
    if (sensors.some(sensor => sensor.id === event.name)) emit('select-sensor', event.name)
  })
  resizeObserver = new ResizeObserver(() => {
    chart?.resize()
    chart?.setOption({ geo: { id: geoId, layoutSize: fittedMapSize() } })
  })
  resizeObserver.observe(element.value)
})

watch(() => [props.observations, props.selected], updateMarkers)
onBeforeUnmount(() => { resizeObserver?.disconnect(); chart?.dispose() })
</script>

<template>
  <div class="map-frame">
    <div class="map-overlay map-orientation" aria-hidden="true"><span>↑</span><span>N</span></div>
    <div class="map-overlay map-tools" aria-label="Geographic view controls">
      <button type="button" aria-label="Zoom in" title="Zoom in" @click="zoom(1.4)"><Plus :size="18" /></button>
      <button type="button" aria-label="Zoom out" title="Zoom out" @click="zoom(1 / 1.4)"><Minus :size="18" /></button>
      <button type="button" aria-label="Reset geographic view" title="Reset geographic view" @click="resetView"><RotateCcw :size="17" /></button>
    </div>
    <div ref="element" class="geographic-canvas" role="img" aria-label="Geographic map of Los Angeles highways and METR-LA observed traffic sensors" data-testid="geographic-map"></div>
    <a class="map-attribution" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">© OpenStreetMap contributors</a>
  </div>
  <div class="speed-legend" aria-label="Observed speed visualization legend">
    <span v-for="category in speedCategories" :key="category.key">
      <i :class="['speed-dot', category.key]" :style="{ '--marker-color': category.color }"></i>{{ category.label }}
    </span>
    <span><i class="speed-dot selected"></i>Selected</span>
  </div>
</template>

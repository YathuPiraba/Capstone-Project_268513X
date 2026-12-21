<script setup lang="ts">
import { computed, defineAsyncComponent, nextTick, onMounted, ref, shallowRef, watch } from 'vue'
import {
  Activity, BookOpen, ChartNoAxesCombined, ChevronLeft, ChevronRight, Clock3, Network,
  GitCompareArrows, MapPin, Pause, Play, Search, Target, Zap,
} from 'lucide-vue-next'
import { useReplay, useRequest } from './useReplay'
import { createReplayApi, type SensorGraph } from './api'
import { useNetworkForecast } from './useNetworkForecast'
import { mapModes } from './networkForecast'
import { mapCategory } from './spatial'
import NetworkForecastPanel from './NetworkForecastPanel.vue'
import ModelArena from './ModelArena.vue'
import GraphIntelligence from './GraphIntelligence.vue'
import ResearchEvaluation from './ResearchEvaluation.vue'
import { validateGraph } from './analytics'

const SpeedChart = defineAsyncComponent(() => import('./SpeedChart.vue'))
const GeographicMap = defineAsyncComponent(() => import('./GeographicMap.vue'))
const api = createReplayApi()
const replay = useReplay(api)

const {
  startup, historyRequest, forecastRequest, metricsRequest, connect, loadHistory, loadMetrics,
  geographyRequest, networkRequest, previousNetworkRequest, geography, networkRows, networkTimestamp, loadGeography, loadNetwork, loadPreviousNetwork,
  meta, sensor, model, horizon, step, requestedStep, cursor, requestedCursor, seeking, lastStep, finalOriginStep, withinOrigins, canRequestForecast,
  playbackSpeed, playing, setStep, togglePlayback, history, requestForecast, clearForecast, hasSensorPin, cases, active,
  metrics, metricRows, metricHorizon, policy, chartMarker: marker, previousNetworkRows,
} = replay

const sections = [
  { key: 'control', label: 'Control Center', title: 'Geographic Control Center', subtitle: 'Los Angeles · Historical traffic replay and sensor-level forecasts', icon: MapPin },
  { key: 'arena', label: 'Model Arena', title: 'Model Arena', subtitle: 'Five forecasting approaches · comparable held-out evaluation', icon: GitCompareArrows },
  { key: 'graph', label: 'Graph Intelligence', title: 'Graph Intelligence', subtitle: 'METR-LA weighted adjacency · directed sensor relationships', icon: Network },
  { key: 'research', label: 'Research & Evaluation', title: 'Research & Evaluation', subtitle: 'Methodology, findings, limitations and reproducibility', icon: BookOpen },
] as const
type Section = typeof sections[number]['key']
const section = ref<Section>('control')
const pageInfo = computed(() => sections.find(item => item.key === section.value)!)
const graphVisited = ref(false)
const graph = shallowRef<SensorGraph>()
const graphRequest = useRequest()
const { loading: graphLoading, error: graphError } = graphRequest
function loadGraph() {
  if (!meta.value || graph.value || graphLoading.value) return
  const ids = meta.value.sensor_ids
  return graphRequest.run(async signal => validateGraph(await api.graph(signal), ids), data => { graph.value = data })
}
async function navigate(target: Section) {
  section.value = target
  if (target === 'graph') { graphVisited.value = true; void loadGraph() }
  await nextTick()
  document.querySelector('header')?.scrollIntoView?.({ block: 'start' })
}
function viewComparison() {
  document.getElementById('case-title')?.scrollIntoView?.({ block: 'start' })
}
watch(meta, () => { if (section.value === 'graph') void loadGraph() })
const { loading: previousNetworkLoading, error: previousNetworkError } = previousNetworkRequest
watch([section, networkTimestamp], () => {
  if (section.value === 'graph') void loadPreviousNetwork()
  else previousNetworkRequest.cancel()
})

const { request: networkPinRequest, targetRequest, requestPin, clearPin, loadTarget,
  mode, modeAvailable, visiblePin, reachedPin, evaluation, evaluationPolicy,
  predictionSummary, selectedPrediction, selectedEvaluation, displayedRows, displayedTime } = useNetworkForecast(api, replay)
const forecastScope = ref<'sensor' | 'network'>('sensor')
const { loading: networkForecasting, error: networkForecastError } = networkPinRequest
const { loading: targetLoading, error: targetError } = targetRequest
const modeLabel = computed(() => mapModes.find(item => item.key === mode.value)?.label ?? 'Observed')

const { loading: connecting, error: connectionError } = startup
const { loading: historyLoading, error: historyError } = historyRequest
const { loading: forecasting, error: forecastError } = forecastRequest
const { loading: metricsLoading, error: metricsError } = metricsRequest
const { loading: geographyLoading, error: geographyError } = geographyRequest
const { loading: networkLoading, error: networkError } = networkRequest
const sensorSearch = ref('')
const sensors = computed(() => meta.value?.sensor_ids.filter(id =>
  id.includes(sensorSearch.value.trim()) || id === sensor.value) ?? [])
function selectMapSensor(id: string) {
  if (meta.value?.sensor_ids.includes(id)) {
    sensorSearch.value = ''
    sensor.value = id
  }
}
const selectedLocation = computed(() => geography.value?.metadata.sensors.find(row => row.sensor_id === sensor.value))
const currentSpeed = computed(() => {
  const row = networkRows.value.find(item => item.sensor_id === sensor.value)
  if (row) return row.speed_mph
  const last = history.value.at(-1)
  return last?.timestamp === cursor.value ? last.speed_mph : null
})
const selectedReadingTime = computed(() => networkTimestamp.value ||
  (history.value.at(-1)?.timestamp === cursor.value ? cursor.value : ''))
const selectedMapRow = computed(() => displayedRows.value.find(row => row.sensor_id === sensor.value))
const mapReading = computed(() => mode.value === 'observed' ? currentSpeed.value : selectedMapRow.value?.value ?? null)
const readingCategory = computed(() => mapCategory(mode.value, mapReading.value, selectedMapRow.value?.excluded))
const readingTime = computed(() => mode.value === 'observed' ? selectedReadingTime.value : displayedTime.value)
const forecastLoading = computed(() => forecastScope.value === 'sensor' ? forecasting.value : networkForecasting.value)
const forecastWaitingForFrame = computed(() => seeking.value && networkLoading.value && !playing.value &&
  withinOrigins.value && !forecastLoading.value && (forecastScope.value === 'network' || !!sensor.value))
function requestSelectedScope() {
  return forecastScope.value === 'sensor' ? requestForecast() : requestPin()
}
const summary = computed(() => {
  const available = networkRows.value.flatMap(row => row.speed_mph === null ? [] : [row.speed_mph])
  return {
    mean: available.length ? available.reduce((sum, value) => sum + value, 0) / available.length : null,
    available: available.length,
    zeros: available.filter(value => value === 0).length,
  }
})
const connectionStatus = computed(() => {
  if (connecting.value) return 'Connecting'
  if (connectionError.value || historyError.value || metricsError.value || forecastError.value || networkError.value || geographyError.value || networkForecastError.value || targetError.value) {
    return meta.value ? 'API request failed' : 'API unavailable'
  }
  return meta.value ? 'API connected' : 'Connecting'
})
const mph = (value: number | null) => value === null ? 'Missing' : value.toFixed(2)
const displayTime = (value: string) => value.replace('T', ' ')
const day = (value: string) => value.slice(0, 10)

onMounted(connect)
</script>

<template>
  <header class="border-b border-line bg-bar">
    <div class="shell flex min-h-19 flex-wrap items-center justify-between gap-3 py-3">
      <div class="flex items-center gap-3">
        <div class="logo"><Activity :size="24" /></div>
        <div><div class="text-xl font-bold tracking-tight">UrbanFlow <span class="text-teal">AI</span></div>
          <div class="text-xs text-muted">METR-LA historical replay</div></div>
      </div>
      <div class="status" role="status" :class="{ ready: connectionStatus === 'API connected' }">
        <span class="status-dot"></span>{{ connectionStatus }}
      </div>
    </div>
    <nav class="shell section-nav" aria-label="Dashboard sections">
      <button v-for="item in sections" :key="item.key" type="button" :aria-current="section === item.key ? 'page' : undefined" @click="navigate(item.key)"><component :is="item.icon" :size="17" />{{ item.label }}</button>
    </nav>
  </header>

  <main class="shell py-5 md:py-6">
    <div class="mb-4 flex flex-wrap items-end justify-between gap-4">
      <div><h1 class="text-2xl font-semibold tracking-tight md:text-3xl">{{ pageInfo.title }}</h1>
        <p class="mt-1 text-sm text-muted">{{ pageInfo.subtitle }}</p></div>
      <span v-if="meta" class="text-xs text-muted">{{ day(meta.forecast_origins.start) }} to {{ day(meta.observations.end) }}</span>
    </div>

    <div v-if="connectionError" class="notice" role="alert">
      Could not connect to the replay API. {{ connectionError }}
      <button type="button" @click="connect">Retry connection</button>
    </div>
    <p v-else-if="!meta" class="card text-muted">Loading replay metadata…</p>

    <template v-if="meta">
      <div v-show="section === 'control'" aria-label="Control Center">
      <div class="network-summary mb-4" aria-label="Current network summary">
        <div><span>METR-LA sensors</span><strong>{{ meta.sensor_ids.length }}</strong></div>
        <div><span>Observed mean (incl. zeros)</span><strong data-testid="network-mean">{{ networkRows.length && summary.mean !== null ? summary.mean.toFixed(1) : '—' }} <small>mph</small></strong></div>
        <div><span>Available readings</span><strong data-testid="network-available">{{ networkRows.length ? summary.available : '—' }} <small>/ {{ meta.sensor_ids.length }}</small></strong></div>
        <div><span>Recorded zeros</span><strong data-testid="network-zeros">{{ networkRows.length ? summary.zeros : '—' }}</strong></div>
      </div>

      <div class="control-workspace mb-5">
        <div class="map-workspace">
        <section class="card geographic-panel order-1" aria-labelledby="map-title">
          <div class="flex flex-wrap items-start justify-between gap-3 mb-3">
            <div><h2 id="map-title"><MapPin /> Traffic network</h2>
              <p class="muted mt-1">{{ modeLabel }} {{ mode === 'error' ? 'per sensor' : 'sensor speeds' }} · {{ geography?.roads.features.length.toLocaleString() ?? '—' }} highway ways</p></div>
            <div class="text-xs text-muted" v-if="displayedTime">
              <span v-if="mode !== 'observed'">Target </span><time :datetime="displayedTime" data-testid="map-timestamp">{{ displayTime(displayedTime) }}</time>
            </div>
            <div class="text-xs text-muted" v-else-if="networkLoading" role="status">Loading current observations…</div>
          </div>
          <div class="mode-controls mb-2" aria-label="Network map mode">
            <button v-for="item in mapModes" :key="item.key" type="button" :aria-pressed="mode === item.key"
              :disabled="!modeAvailable(item.key)" @click="mode = item.key">{{ item.label }}</button>
          </div>
          <p v-if="!visiblePin" class="text-xs text-muted mb-2">Request a network forecast to visualize predictions and target-time errors.</p>
          <p v-else-if="!reachedPin" class="text-xs text-muted mb-2">Target actual and absolute error become available at {{ displayTime(visiblePin.target_timestamp) }}.</p>
          <p v-else-if="targetLoading" class="text-xs text-muted mb-2" role="status">Loading exact target observations…</p>
          <p v-else-if="targetError" class="notice mb-2" role="alert">Target observations unavailable. {{ targetError }} <button type="button" @click="loadTarget">Retry target</button></p>
          <NetworkForecastPanel v-if="visiblePin" :pin="visiblePin" :model-label="meta.models[visiblePin.model]"
            :summary="predictionSummary" :evaluation="evaluation" v-model:policy="evaluationPolicy" @clear="clearPin" />
          <GeographicMap v-if="geography" :geography="geography" :readings="displayedRows" :mode="mode"
            :selected="sensor" :timestamp="displayedTime" @select-sensor="selectMapSensor" />
          <div v-else class="map-unavailable" role="status">
            <p v-if="geographyError" role="alert">Geographic assets unavailable. {{ geographyError }}
              <button type="button" class="mt-3" @click="loadGeography">Retry geography</button></p>
            <p v-else>{{ geographyLoading ? 'Loading verified highway geometry and sensor locations…' : 'Waiting for geographic assets…' }}</p>
          </div>
          <p v-if="networkError" class="notice mt-3" role="alert">Could not load {{ seeking ? 'the requested replay frame' : 'network observations' }}. {{ networkError }}
            <button type="button" @click="loadNetwork">{{ seeking ? 'Retry replay frame' : 'Retry network observations' }}</button></p>
          <p class="muted text-xs mt-2" v-if="mode === 'predicted'">Predicted zeros are model outputs. Negative and above-70 mph predictions are flagged and preserved. Road lines remain geographic context.</p>
          <p class="muted text-xs mt-2" v-else-if="mode === 'error'">Fixed absolute-error bands are visualization categories. Excluded and unavailable targets have distinct markers. Road lines remain geographic context.</p>
          <p class="muted text-xs mt-2" v-else>Marker size follows observed speed within the fixed color bands. Recorded zeros have uncertain meaning. Road lines provide neutral geographic context.</p>
          <section class="replay-controls" aria-labelledby="replay-title">
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div><h2 id="replay-title"><Clock3 /> Replay timeline</h2>
            <p class="muted mt-1" data-testid="seek-status">{{ seeking && !playing ? `${networkError ? 'Unable to seek to' : 'Seeking to'} ${displayTime(requestedCursor)}` : playing ? 'Playing historical observations · five-minute steps' : 'Five-minute steps · Dataset time' }}</p></div>
          <time class="clock" :datetime="cursor" data-testid="cursor">{{ displayTime(cursor) }}</time>
        </div>
        <label class="sr-only" for="timeline">Replay timeline position</label>
        <input id="timeline" class="timeline my-4" type="range" min="0" :max="lastStep" step="1"
          :value="requestedStep" :aria-valuetext="displayTime(requestedCursor)"
          @input="setStep(Number(($event.target as HTMLInputElement).value))">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div class="flex flex-wrap items-center gap-2">
            <button type="button" aria-label="Previous five minutes" title="Previous five minutes"
              :disabled="requestedStep === 0" @click="setStep(requestedStep - 1)"><ChevronLeft :size="16" /></button>
            <button type="button" class="action" :disabled="step === lastStep || !!historyError || !!networkError"
              @click="togglePlayback"><Pause v-if="playing" :size="16" /><Play v-else :size="16" />{{ playing ? 'Pause' : 'Play' }}</button>
            <button type="button" aria-label="Next five minutes" title="Next five minutes"
              :disabled="requestedStep === lastStep" @click="setStep(requestedStep + 1)"><ChevronRight :size="16" /></button>
            <select v-model.number="playbackSpeed" class="w-auto" aria-label="Playback speed">
              <option :value="1">1×</option><option :value="2">2×</option><option :value="4">4×</option>
            </select>
          </div>
          <button type="button" class="text-xs" @click="setStep(finalOriginStep)">Jump to final forecast origin</button>
        </div>
          </section>
          <details class="provenance mt-3">
            <summary>Geographic provenance &amp; interpretation</summary>
            <p>Traffic observations are from the 2012 METR-LA dataset. The map uses modern OpenStreetMap highway geometry acquired on 18 December 2026. It is separate from the weighted DCGRU adjacency graph. Geographic proximity does not establish a validated sensor-to-road or carriageway association. The speed bands are visualization categories.</p>
          </details>
        </section>

        </div>

        <aside class="sensor-workspace">
        <section class="card flex min-w-0 flex-col order-2" aria-labelledby="history-title">
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div><h2 id="history-title"><ChartNoAxesCombined /> Sensor inspection</h2>
              <p class="muted mt-1">Sensor {{ sensor || '—' }}</p></div>
            <div class="text-right">
              <div class="reading" :style="{ color: readingCategory.color }" data-testid="selected-speed">{{ selectedMapRow?.excluded ? 'Excluded' : mph(mapReading) }} <span v-if="mapReading !== null">mph</span></div>
              <p class="text-xs mt-1" :style="{ color: readingCategory.color }">{{ mode === 'observed' ? '' : `${modeLabel} · ` }}{{ readingCategory.description }}</p>
              <p v-if="readingTime" class="text-xs text-muted mt-1 tabular-nums">{{ mode === 'predicted' ? 'Forecast for' : 'As of' }} {{ displayTime(readingTime) }}</p>
            </div>
          </div>
          <p v-if="selectedLocation" class="text-xs text-muted mt-2 tabular-nums" data-testid="sensor-coordinates">{{ selectedLocation.latitude.toFixed(5) }}° latitude · {{ selectedLocation.longitude.toFixed(5) }}° longitude</p>
          <div class="mt-4 grid gap-3 sm:grid-cols-2">
            <label><span>Find a sensor ID</span>
              <span class="search"><Search :size="15" /><input v-model="sensorSearch" type="search" placeholder="Search IDs"></span>
            </label>
            <label><span>Selected sensor</span>
              <select v-model="sensor" aria-label="Selected sensor">
                <option v-for="id in sensors" :key="id" :value="id">{{ id }}</option>
              </select>
            </label>
          </div>
          <p v-if="sensorSearch && !sensors.some(id => id.includes(sensorSearch.trim()))" class="muted mt-2">No matching sensor IDs.</p>
          <dl v-if="visiblePin && selectedPrediction" class="details mt-3 border-t border-line pt-3" data-testid="network-sensor-inspection">
            <dt v-if="mode !== 'observed'">Current observed</dt><dd v-if="mode !== 'observed'">{{ mph(currentSpeed) }}<template v-if="currentSpeed !== null"> mph</template></dd>
            <dt>Pinned network prediction</dt><dd>{{ mph(selectedPrediction.prediction_mph) }}<template v-if="selectedPrediction.prediction_mph !== null"> mph</template></dd>
            <dt>Pinned target</dt><dd>{{ displayTime(visiblePin.target_timestamp) }}</dd>
            <template v-if="selectedEvaluation">
              <dt>Target actual</dt><dd>{{ mph(selectedEvaluation.actual) }}<template v-if="selectedEvaluation.actual !== null"> mph</template></dd>
              <dt>Absolute error</dt><dd>{{ selectedEvaluation.error === null ? selectedEvaluation.excluded ? 'Excluded' : 'Unavailable' : mph(selectedEvaluation.error) + ' mph' }}</dd>
              <dt>Target eligibility</dt><dd>{{ selectedEvaluation.eligible ? 'Eligible' : selectedEvaluation.excluded ? 'Excluded' : 'Unavailable' }}</dd>
            </template>
          </dl>
          <p v-if="historyError" class="notice mt-3" role="alert">
            Could not load observations. {{ historyError }} <button @click="loadHistory">Retry observations</button>
          </p>
          <p v-else-if="historyLoading && !history.length" class="muted mt-3" role="status">Loading observations…</p>
          <p v-else-if="!history.length" class="muted mt-3">No observations for this selection.</p>
          <div class="mt-4 flex flex-wrap justify-between gap-1 text-xs text-muted">
            <span>Recent speed history · up to 12 steps</span>
            <span v-if="history.length">As of {{ displayTime(history[history.length - 1].timestamp) }}</span>
          </div>
          <SpeedChart :history="history" :marker="marker" />
          <div class="mt-2 flex flex-wrap gap-x-5 gap-y-2 text-xs text-muted">
            <span><i class="legend bg-teal"></i>Observed history</span>
            <span v-if="marker"><i class="legend rotate-45 bg-cyan"></i>Pinned forecast</span>
            <span v-if="marker?.actual !== null && marker?.actual !== undefined"><i class="legend bg-amber"></i>Target observation</span>
          </div>
        </section>

        <section class="card min-w-0 order-3" aria-labelledby="forecast-title">
          <h2 id="forecast-title"><Target /> Forecast request</h2>
          <div class="mt-4 grid gap-3">
            <div><span class="text-xs text-muted">Forecast scope · frozen predictions</span>
              <div class="mode-controls mt-1" aria-label="Forecast scope">
                <button type="button" :aria-pressed="forecastScope === 'sensor'" @click="forecastScope = 'sensor'">Selected sensor</button>
                <button type="button" :aria-pressed="forecastScope === 'network'" @click="forecastScope = 'network'">Entire network</button>
              </div>
            </div>
            <label><span>Model</span><select v-model="model">
              <option v-for="(name, key) in meta.models" :key="key" :value="key">{{ name }}</option>
            </select></label>
            <label><span>Forecast horizon</span><select v-model.number="horizon">
              <option v-for="value in meta.horizon_minutes" :key="value" :value="value">+{{ value }} minutes</option>
            </select></label>
            <button class="action justify-center" type="button" :class="{ 'forecast-frame-pending': forecastWaitingForFrame }"
              :disabled="forecastLoading || !canRequestForecast || (forecastScope === 'sensor' && !sensor)"
              :aria-describedby="!withinOrigins ? 'forecast-unavailable' : forecastWaitingForFrame ? 'seek-status' : undefined" @click="requestSelectedScope">
              <Zap :size="15" />{{ forecastLoading ? 'Loading forecasts…' : forecastScope === 'network' ? 'Request network forecast' : 'Request forecast' }}
            </button>
            <button v-if="networkForecasting" type="button" @click="clearPin">Cancel network forecast</button>
            <p v-if="networkForecastError" class="notice" role="alert">Network forecast request failed. {{ networkForecastError }}
              <button v-if="canRequestForecast" @click="requestPin">Retry network forecast</button></p>
            <p v-if="!withinOrigins" id="forecast-unavailable" class="muted">
              The saved forecasts for all three horizons end at origin
              <strong class="text-ink">{{ displayTime(meta.forecast_origins.end) }}</strong>.
              Observations continue through {{ displayTime(meta.observations.end) }}.
              Use “Jump to final forecast origin” to request another forecast.
            </p>
            <p v-if="forecastError" class="notice" role="alert">Forecast request failed. {{ forecastError }}
              <button v-if="canRequestForecast" @click="requestForecast">Retry forecast</button></p>
          </div>
          <div class="mt-4 border-t border-line pt-4">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <h3 class="text-sm font-semibold">Pinned sensor forecast</h3>
              <button v-if="hasSensorPin" type="button" class="text-xs" @click="clearForecast">Clear sensor pin</button>
            </div>
            <p v-if="!active" class="muted mt-2">{{ hasSensorPin ? 'The pinned forecast becomes visible again when replay reaches its origin.' : 'Request a selected-sensor forecast to pin it while the replay advances.' }}</p>
            <template v-else>
              <p class="mt-2 text-sm text-cyan">Sensor {{ active.sensor }} · {{ meta.models[active.model] }} · +{{ active.horizon }} min</p>
              <dl class="details mt-3">
                <dt>Origin</dt><dd>{{ displayTime(active.origin) }}</dd>
                <dt>Target</dt><dd>{{ displayTime(active.target) }}</dd>
                <dt>Predicted</dt><dd>{{ mph(active.prediction) }}<template v-if="active.prediction !== null"> mph</template></dd>
                <template v-if="active.arrived">
                  <dt>Actual</dt><dd data-testid="actual">{{ mph(active.actual) }}<template v-if="active.actual !== null"> mph</template></dd>
                  <dt>Absolute error</dt><dd>{{ active.error === null ? 'Unavailable' : mph(active.error) + ' mph' }}</dd>
                  <dt>Primary mask</dt><dd>{{ active.primary ? 'Eligible' : 'Excluded' }}</dd>
                  <dt>Zero-inclusive mask</dt><dd>{{ active.sensitivity ? 'Eligible' : 'Excluded' }}</dd>
                </template>
              </dl>
              <p v-if="!active.arrived" class="muted mt-3">Actual speed appears when replay reaches the target.</p>
              <button type="button" class="mt-3" @click="viewComparison">View selected-sensor comparison</button>
            </template>
          </div>
        </section>
        </aside>
      </div>
        <section class="card mb-5 min-w-0" aria-labelledby="case-title">
          <h2 id="case-title"><GitCompareArrows /> Selected-sensor forecast comparison</h2>
          <p v-if="!active" class="muted mt-2">{{ hasSensorPin ? 'The comparison becomes visible again when replay reaches the pinned origin.' : 'Request a forecast to compare models for the same sensor, origin and horizon.' }}</p>
          <template v-else>
            <p class="muted mt-1">Sensor {{ active.sensor }} · {{ displayTime(active.origin) }} · +{{ active.horizon }} min · Target {{ displayTime(active.target) }}</p>
            <p class="text-xs text-muted mt-2">Replay {{ displayTime(cursor) }} · {{ active.arrived ? 'Target observation available' : 'Target observation hidden until the target time' }}</p>
            <div class="mt-3 overflow-x-auto"><table>
              <thead><tr><th scope="col">Model</th><th scope="col">Prediction (mph)</th>
                <template v-if="active.arrived"><th scope="col">Actual (mph)</th><th scope="col">Absolute error (mph)</th></template>
              </tr></thead>
              <tbody><tr v-for="row in cases" :key="row.model">
                <th scope="row" :class="{ 'text-cyan': row.model === active.model }">{{ meta.models[row.model] }}</th>
                <td>{{ mph(row.prediction) }}</td>
                <template v-if="active.arrived"><td>{{ mph(row.actual) }}</td><td>{{ row.error === null ? 'Unavailable' : mph(row.error) }}</td></template>
              </tr></tbody>
            </table></div>
          </template>
        </section>
      </div>
      <div v-show="section === 'arena'" aria-label="Model Arena">
        <ModelArena :metrics="metrics" :rows="metricRows" :loading="metricsLoading" :error="metricsError" v-model:horizon="metricHorizon" v-model:policy="policy" @retry="loadMetrics" />
      </div>
      <div v-if="graphVisited" v-show="section === 'graph'" aria-label="Graph Intelligence">
        <GraphIntelligence :graph="graph" :geography="geography" :rows="networkRows" :previous-rows="previousNetworkRows" :previous-loading="previousNetworkLoading" :previous-error="previousNetworkError" :history="history" :timestamp="networkTimestamp" :sensor="sensor" :loading="graphLoading" :error="graphError" @select="selectMapSensor" @retry="loadGraph" @retry-previous="loadPreviousNetwork" />
      </div>
      <div v-show="section === 'research'" aria-label="Research and Evaluation"><ResearchEvaluation :metrics="metrics" /></div>
    </template>
  </main>
</template>

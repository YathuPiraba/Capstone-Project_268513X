<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, ref } from 'vue'
import {
  Activity, ArrowDownRight, ChartNoAxesCombined, ChevronLeft, ChevronRight, Clock3,
  GitCompareArrows, MapPin, Pause, Play, Search, Target, Zap,
} from 'lucide-vue-next'
import { useReplay } from './useReplay'
import { speedCategory } from './spatial'

const SpeedChart = defineAsyncComponent(() => import('./SpeedChart.vue'))
const GeographicMap = defineAsyncComponent(() => import('./GeographicMap.vue'))

const {
  startup, historyRequest, forecastRequest, metricsRequest, connect, loadHistory, loadMetrics,
  geographyRequest, networkRequest, geography, networkRows, networkTimestamp, loadGeography, loadNetwork,
  meta, sensor, model, horizon, step, requestedStep, cursor, requestedCursor, seeking, lastStep, finalOriginStep, withinOrigins,
  playbackSpeed, playing, setStep, togglePlayback, history, requestForecast, cases, active,
  metricRows, metricHorizon, policy, chartMarker: marker,
} = useReplay()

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
  if (connectionError.value || historyError.value || metricsError.value || forecastError.value || networkError.value || geographyError.value) {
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
  </header>

  <main class="shell py-5 md:py-6">
    <div class="mb-4 flex flex-wrap items-end justify-between gap-4">
      <div><h1 class="text-2xl font-semibold tracking-tight md:text-3xl">Geographic Control Center</h1>
        <p class="mt-1 text-sm text-muted">Los Angeles · Historical traffic replay and sensor-level forecasts</p></div>
      <span v-if="meta" class="text-xs text-muted">{{ day(meta.forecast_origins.start) }} to {{ day(meta.observations.end) }}</span>
    </div>

    <div v-if="connectionError" class="notice" role="alert">
      Could not connect to the replay API. {{ connectionError }}
      <button type="button" @click="connect">Retry connection</button>
    </div>
    <p v-else-if="!meta" class="card text-muted">Loading replay metadata…</p>

    <template v-if="meta">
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
              <p class="muted mt-1">Observed sensor speeds · {{ geography?.roads.features.length.toLocaleString() ?? '—' }} highway ways</p></div>
            <div class="text-xs text-muted" v-if="networkTimestamp">
              <span class="sr-only">Displayed observations at </span><time :datetime="networkTimestamp" data-testid="map-timestamp">{{ displayTime(networkTimestamp) }}</time>
            </div>
            <div class="text-xs text-muted" v-else-if="networkLoading" role="status">Loading current observations…</div>
          </div>
          <GeographicMap v-if="geography" :geography="geography" :observations="networkRows"
            :selected="sensor" :timestamp="networkTimestamp" @select-sensor="selectMapSensor" />
          <div v-else class="map-unavailable" role="status">
            <p v-if="geographyError" role="alert">Geographic assets unavailable. {{ geographyError }}
              <button type="button" class="mt-3" @click="loadGeography">Retry geography</button></p>
            <p v-else>{{ geographyLoading ? 'Loading verified highway geometry and sensor locations…' : 'Waiting for geographic assets…' }}</p>
          </div>
          <p v-if="networkError" class="notice mt-3" role="alert">Could not load {{ seeking ? 'the requested replay frame' : 'network observations' }}. {{ networkError }}
            <button type="button" @click="loadNetwork">{{ seeking ? 'Retry replay frame' : 'Retry network observations' }}</button></p>
          <p class="muted text-xs mt-2">Marker size follows observed speed within the fixed color bands. Recorded zeros have uncertain meaning. Road lines provide neutral geographic context.</p>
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
              <div class="reading" :style="{ color: speedCategory(currentSpeed).color }" data-testid="selected-speed">{{ mph(currentSpeed) }} <span v-if="currentSpeed !== null">mph</span></div>
              <p class="text-xs mt-1" :style="{ color: speedCategory(currentSpeed).color }">{{ speedCategory(currentSpeed).description }}</p>
              <p v-if="selectedReadingTime" class="text-xs text-muted mt-1 tabular-nums">As of {{ displayTime(selectedReadingTime) }}</p>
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
            <label><span>Model</span><select v-model="model">
              <option v-for="(name, key) in meta.models" :key="key" :value="key">{{ name }}</option>
            </select></label>
            <label><span>Forecast horizon</span><select v-model.number="horizon">
              <option v-for="value in meta.horizon_minutes" :key="value" :value="value">+{{ value }} minutes</option>
            </select></label>
            <button class="action justify-center" type="button" :disabled="forecasting || seeking || !withinOrigins || !sensor"
              :aria-describedby="!withinOrigins ? 'forecast-unavailable' : undefined" @click="requestForecast">
              <Zap :size="15" />{{ forecasting ? 'Loading forecasts…' : 'Request forecast' }}
            </button>
            <p v-if="!withinOrigins" id="forecast-unavailable" class="muted">
              The saved forecasts for all three horizons end at origin
              <strong class="text-ink">{{ displayTime(meta.forecast_origins.end) }}</strong>.
              Observations continue through {{ displayTime(meta.observations.end) }}.
              Use “Jump to final forecast origin” to request another forecast.
            </p>
            <p v-if="forecastError" class="notice" role="alert">Forecast request failed. {{ forecastError }}
              <button v-if="withinOrigins" @click="requestForecast">Retry forecast</button></p>
          </div>
          <div class="mt-4 border-t border-line pt-4">
            <h3 class="text-sm font-semibold">Pinned forecast</h3>
            <p v-if="!active" class="muted mt-2">Request a forecast to pin it while the replay advances.</p>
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
            </template>
          </div>
        </section>
        </aside>
      </div>

        <section class="card mb-5 min-w-0" aria-labelledby="case-title">
          <h2 id="case-title"><GitCompareArrows /> Forecast comparison</h2>
          <p v-if="!active" class="muted mt-2">Request a forecast to compare models for the same sensor, origin and horizon.</p>
          <template v-else>
            <p class="muted mt-1">Sensor {{ active.sensor }} · {{ displayTime(active.origin) }} · +{{ active.horizon }} min</p>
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

        <section class="card min-w-0" aria-labelledby="metrics-title">
          <h2 id="metrics-title"><ArrowDownRight /> Locked-test performance</h2>
          <p class="muted mt-1">Held-out test metrics across all eligible observations.</p>
          <div class="mt-3 grid gap-3 sm:grid-cols-[auto_1fr]">
            <label><span>Metric horizon</span><select v-model.number="metricHorizon">
              <option v-for="value in meta.horizon_minutes" :key="value" :value="value">+{{ value }} min</option>
            </select></label>
            <label><span>Evaluation policy</span><select v-model="policy">
              <option value="finite_nonzero_targets">Primary · finite, nonzero</option>
              <option value="all_finite_targets_including_zeros">Sensitivity · finite, including zeros</option>
            </select></label>
          </div>
          <p class="muted mt-2">Recorded zeros have uncertain meaning. The primary policy excludes zero targets; the sensitivity policy includes all finite targets, including zeros.</p>
          <p v-if="metricsError" class="notice mt-3" role="alert">Could not load metrics. {{ metricsError }}
            <button @click="loadMetrics">Retry metrics</button></p>
          <p v-else-if="metricsLoading" class="muted mt-3" role="status">Loading published metrics…</p>
          <p v-else-if="!metricRows.length" class="muted mt-3">No metrics for this selection.</p>
          <div v-else class="mt-3 overflow-x-auto"><table>
            <thead><tr><th scope="col">Model</th><th scope="col">MAE (mph)</th><th scope="col">RMSE (mph)</th></tr></thead>
            <tbody><tr v-for="row in metricRows" :key="row.model">
              <th scope="row">{{ row.model_label }}</th>
              <td>{{ row.mae_mph?.toFixed(3) ?? 'Unavailable' }}</td>
              <td>{{ row.rmse_mph?.toFixed(3) ?? 'Unavailable' }}</td>
            </tr></tbody>
          </table></div>
          <p v-if="metricRows[0]" class="muted mt-3">{{ metricRows[0].eligible_count.toLocaleString() }} eligible targets per model</p>
        </section>
    </template>
  </main>
</template>

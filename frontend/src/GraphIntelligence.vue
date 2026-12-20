<script setup lang="ts">
import { computed, defineAsyncComponent } from 'vue'
import { Network, MapPin } from 'lucide-vue-next'
import { neighbors } from './analytics'
import type { Observation, SensorGraph } from './api'
import type { GeographicData } from './spatial'

const GeographicMap = defineAsyncComponent(() => import('./GeographicMap.vue'))
const SpeedChart = defineAsyncComponent(() => import('./SpeedChart.vue'))
const props = defineProps<{ graph?: SensorGraph; geography?: GeographicData; rows: Observation[]; previousRows: Observation[]; previousLoading: boolean; previousError: string; history: Observation[]; timestamp: string; sensor: string; loading: boolean; error: string }>()
const emit = defineEmits<{ select: [id: string]; retry: []; 'retry-previous': [] }>()
const links = computed(() => props.graph ? neighbors(props.graph, props.sensor) : {incoming:[], outgoing:[]})
const edges = computed(() => [...links.value.incoming, ...links.value.outgoing])
const readings = computed(() => props.rows.map(row => ({sensor_id:row.sensor_id,value:row.speed_mph})))
const observed = computed(() => new Map(props.rows.map(row => [row.sensor_id,row.speed_mph])))
const previous = computed(() => new Map(props.previousRows.map(row => [row.sensor_id,row.speed_mph])))
const speed = (id: string) => observed.value.get(id)?.toFixed(2) ?? 'Unavailable'
function change(id: string): number | null {
  const value = observed.value.get(id), last = previous.value.get(id)
  return value == null || last == null ? null : Number((value - last).toFixed(2))
}
const neighborRows = computed(() => ({
  incoming: links.value.incoming.map(edge => ({ id: edge.source, weight: edge.weight, delta: change(edge.source) })),
  outgoing: links.value.outgoing.map(edge => ({ id: edge.target, weight: edge.weight, delta: change(edge.target) })),
}))
const weightExplanation = 'Original directed adjacency weight (0–1). A larger value indicates a stronger configured graph relationship.'
const deltaText = (delta: number | null) => delta === null ? '—' : `${delta > 0 ? '+' : ''}${delta.toFixed(2)}`
</script>

<template>
  <p v-if="error" class="notice" role="alert">Graph unavailable. {{ error }} <button @click="emit('retry')">Retry graph</button></p>
  <p v-else-if="loading || !graph" class="card muted">Loading verified adjacency…</p>
  <template v-if="graph">
    <div class="network-summary mb-4" aria-label="Graph statistics">
      <div><span>Sensor nodes</span><strong>{{ graph.sensor_ids.length }}</strong></div>
      <div><span>Directed non-self connections</span><strong>{{ graph.non_self_edge_count.toLocaleString() }}</strong></div>
      <div><span>Recorded self-loops</span><strong>{{ graph.self_loop_count }}</strong></div>
      <div><span>Density excluding self-loops</span><strong>{{ (graph.density_excluding_self*100).toFixed(2) }}%</strong></div>
    </div>
    <p class="muted mb-4">{{ graph.edge_count.toLocaleString() }} total nonzero entries including self-loops; {{ (graph.density_including_self*100).toFixed(2) }}% density including self-loops. {{ graph.zero_non_self_in_degree }} nodes have no non-self incoming edges; {{ graph.zero_non_self_out_degree }} have no non-self outgoing edges.</p>
    <div class="graph-workspace">
      <div class="grid min-w-0 content-start gap-4">
      <section class="card geographic-panel min-w-0" aria-labelledby="graph-map-title">
        <h2 id="graph-map-title"><MapPin /> Connected sensor context</h2>
        <p class="muted mt-1 mb-3">Observed speeds at {{ timestamp.replace('T',' ') }} · directed adjacency connections</p>
        <GeographicMap v-if="geography" :geography="geography" :readings="readings" mode="observed" :selected="sensor" :timestamp="timestamp" :graph-edges="edges" @select-sensor="emit('select',$event)" />
        <p v-else class="muted">Geographic coordinates or road geometry are unavailable.</p>
        <p class="muted mt-3">Arrows show direction in the weighted adjacency. Roads provide geographic context. Graph edges do not identify verified physical road segments, congestion, causal influence or feature importance.</p>
      </section>
      <section class="card flex min-w-0 flex-col" aria-labelledby="graph-history-title">
        <h2 id="graph-history-title">Selected sensor observed history</h2>
        <p class="muted mt-1">Sensor {{ sensor }} · up to 12 historical steps as of {{ timestamp.replace('T',' ') }}</p>
        <SpeedChart :history="history" />
      </section>
      <section class="card"><h2>How connected sensors help forecasting</h2>
        <p class="muted mt-2">Each sensor is a point in the traffic network. The weighted graph describes which sensors the model can connect, and how strongly. DCGRU uses historical speeds from connected sensors alongside the selected sensor's own history to learn spatial and temporal traffic patterns.</p>
        <details class="provenance mt-3"><summary>Technical graph details</summary><p>A[i,j] is the directed weight from row sensor i to column sensor j. DCGRU uses forward and reverse row-normalized random-walk supports with diffusion order two. The original adjacency is separate from the modern OpenStreetMap road layer.</p></details>
      </section>
      </div>
      <section class="card min-w-0" aria-labelledby="graph-neighbors-title">
        <h2 id="graph-neighbors-title"><Network /> Sensor connections</h2>
        <label class="mt-4">Selected sensor<select :value="sensor" @change="emit('select',($event.target as HTMLSelectElement).value)"><option v-for="id in graph.sensor_ids" :key="id" :value="id">{{ id }}</option></select></label>
        <p class="mt-3 text-cyan font-semibold">{{ sensor }} · {{ speed(sensor) }} mph observed</p>
        <p class="muted mt-1">Incoming {{ links.incoming.length }} · Outgoing {{ links.outgoing.length }} · self-loop excluded</p>
        <div v-for="direction in (['incoming','outgoing'] as const)" :key="direction" class="mt-5">
          <h3 class="font-semibold capitalize" :class="direction==='incoming'?'text-amber':'text-teal'">{{ direction }} neighbors ({{ links[direction].length }})</h3>
          <p v-if="!links[direction].length" class="muted mt-2">No non-self connections in this direction.</p>
          <div v-else class="neighbor-table mt-2" tabindex="0" :aria-label="`${direction} sensor connections`"><table><thead><tr><th scope="col">Sensor</th><th scope="col" :title="weightExplanation">Weight <span aria-hidden="true">ⓘ</span></th><th scope="col">mph</th><th scope="col">Δ mph</th></tr></thead><tbody>
            <tr v-for="row in neighborRows[direction]" :key="row.id"><th scope="row"><button class="neighbor-link" @click="emit('select',row.id)">{{ row.id }}</button></th><td :title="weightExplanation">{{ row.weight.toFixed(5) }}</td><td>{{ speed(row.id) }}</td><td :class="row.delta === null || row.delta === 0 ? 'text-muted' : row.delta > 0 ? 'text-teal' : 'text-[#f08383]'">{{ deltaText(row.delta) }}</td></tr>
          </tbody></table></div>
        </div>
        <p v-if="previousLoading" class="text-xs text-muted mt-3" role="status">Loading the preceding five-minute observations…</p>
        <p v-else-if="previousError" class="text-xs text-amber mt-3" role="alert">Previous observations unavailable. <button type="button" @click="emit('retry-previous')">Retry</button></p>
        <p class="text-xs text-muted mt-3">Δ mph = current speed minus the preceding five-minute observation. <span class="text-teal">Positive</span> means speed increased; <span class="text-[#f08383]">negative</span> means speed decreased. A dash indicates unavailable data.</p>
        <p class="text-xs text-muted mt-2">Weights are original adjacency values. Higher weights indicate stronger configured graph relationships.</p>
      </section>
    </div>
  </template>
</template>

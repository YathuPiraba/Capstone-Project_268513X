<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChartNoAxesCombined, GitCompareArrows } from 'lucide-vue-next'
import { horizons, lowestError, spatialComparison, type MetricKey } from './analytics'
import type { Horizon, Metric, Policy } from './api'

const props = defineProps<{ metrics: Metric[]; rows: Metric[]; loading: boolean; error: string }>()
const horizon = defineModel<Horizon>('horizon', { required: true })
const policy = defineModel<Policy>('policy', { required: true })
const emit = defineEmits<{ retry: [] }>()
const metric = ref<MetricKey>('mae_mph')
const label = computed(() => metric.value === 'mae_mph' ? 'MAE' : 'RMSE')
const winners = computed(() => lowestError(props.rows, metric.value))
const filtered = computed(() => props.metrics.filter(row => row.mask_policy === policy.value))
const scale = computed(() => Math.max(1, ...props.rows.map(row => row[metric.value] ?? 0)))
const multiScale = computed(() => Math.max(1, ...filtered.value.map(row => row[metric.value] ?? 0)))
const comparison = computed(() => spatialComparison(props.metrics, policy.value))
const number = (value: number | null) => value === null ? 'Unavailable' : value.toFixed(3)
const percent = (value: number | null) => value === null ? 'Unavailable' : `${value > 0 ? '+' : ''}${value.toFixed(2)}%`
const colors: Record<string, string> = {persistence:'#99a9bd', historical_average:'#ad9be7', xgboost:'#f6ca79', gru:'#8fc8ff', dcrnn:'#2dd4bf'}
</script>

<template>
  <section class="card mb-5" aria-labelledby="metrics-title">
    <h2 id="metrics-title"><ChartNoAxesCombined /> Locked-test performance</h2>
    <p class="muted mt-1">All eligible observations in the common held-out test set. Lower error is better.</p>
    <div class="arena-controls mt-4">
      <label>Metric horizon<select v-model.number="horizon"><option v-for="h in horizons" :key="h" :value="h">+{{ h }} min</option></select></label>
      <label>Metric<select v-model="metric"><option value="mae_mph">MAE</option><option value="rmse_mph">RMSE</option></select></label>
      <label>Evaluation policy<select v-model="policy"><option value="finite_nonzero_targets">Primary · finite, nonzero</option><option value="all_finite_targets_including_zeros">Sensitivity · finite, including zeros</option></select></label>
    </div>
    <p class="muted mt-3">Recorded zeros have uncertain meaning. The primary policy excludes zero targets.</p>
    <p v-if="error" class="notice mt-3" role="alert">{{ error }} <button @click="emit('retry')">Retry metrics</button></p>
    <p v-else-if="loading" class="muted mt-3">Loading verified metrics…</p>
    <div v-if="rows.length" class="arena-comparison mt-4">
      <div aria-label="Comparative error bar chart" class="space-y-4">
        <div v-for="row in rows" :key="row.model" class="bar-row">
          <span>{{ row.model_label }}</span><div class="bar-track"><i :style="{width: `${(row[metric] ?? 0) / scale * 100}%`, background: colors[row.model]}" /></div><strong>{{ number(row[metric]) }}</strong>
        </div>
        <p class="text-xs text-muted">{{ label }} (mph) · common zero-based scale</p>
      </div>
      <div class="min-w-0 overflow-x-auto"><table><thead><tr><th>Model</th><th>MAE (mph)</th><th>RMSE (mph)</th><th>Eligible</th></tr></thead>
        <tbody><tr v-for="row in rows" :key="row.model"><th scope="row">{{ row.model_label }} <span v-if="winners.includes(row.model)" class="winner">Lowest {{ label }}</span></th><td :class="{'text-teal':metric==='mae_mph'&&winners.includes(row.model)}">{{ number(row.mae_mph) }}</td><td :class="{'text-teal':metric==='rmse_mph'&&winners.includes(row.model)}">{{ number(row.rmse_mph) }}</td><td>{{ row.eligible_count.toLocaleString() }}</td></tr></tbody></table>
        <p class="text-xs text-muted mt-3">{{ rows[0].excluded_count.toLocaleString() }} excluded targets per model.</p>
      </div>
    </div>
  </section>
  <section class="card mb-5" aria-labelledby="multi-title">
    <h2 id="multi-title"><ChartNoAxesCombined /> Multi-horizon performance</h2>
    <p class="muted mt-1">{{ label }} (mph) under the selected evaluation policy. Each horizon is evaluated independently.</p>
    <div class="multi-horizon mt-4">
      <div v-for="h in horizons" :key="h" class="min-w-0"><h3 class="mb-3 font-semibold text-cyan">+{{ h }} minutes</h3>
        <div v-for="row in filtered.filter(r => r.horizon_minutes===h)" :key="row.model" class="horizon-row"><span>{{ row.model_label }}</span><strong>{{ number(row[metric]) }}</strong><div class="bar-track"><i :style="{width:`${(row[metric]??0)/multiScale*100}%`,background:colors[row.model]}" /></div></div>
      </div>
    </div>
  </section>
  <section class="card mb-5" aria-labelledby="spatial-comparison-title">
    <h2 id="spatial-comparison-title"><GitCompareArrows /> Spatial versus temporal forecasting</h2>
    <p class="muted mt-1">GRU-128 versus DCGRU-64 · MAE · selected evaluation policy</p>
    <div class="overflow-x-auto mt-4"><table><thead><tr><th>Horizon</th><th>GRU (mph)</th><th>DCGRU (mph)</th><th>GRU − DCGRU (mph)</th><th>Relative improvement</th></tr></thead>
      <tbody><tr v-for="row in comparison.rows" :key="row.horizon"><th>+{{ row.horizon }} min</th><td>{{ number(row.gru) }}</td><td>{{ number(row.dcgru) }}</td><td>{{ row.difference.toFixed(4) }}</td><td :class="(row.improvement??0)<0?'text-amber':'text-teal'">{{ percent(row.improvement) }}</td></tr>
      <tr v-if="comparison.aggregate"><th>Equal-horizon mean</th><td>{{ number(comparison.aggregate.gru) }}</td><td>{{ number(comparison.aggregate.dcgru) }}</td><td>{{ (comparison.aggregate.gru-comparison.aggregate.dcgru).toFixed(4) }}</td><td :class="(comparison.improvement??0)<0?'text-amber':'text-teal'">{{ percent(comparison.improvement) }}</td></tr></tbody></table></div>
    <p class="muted mt-3">Positive values mean lower DCGRU error. The equal-horizon mean weights each horizon equally. Architectural differences prevent isolation of the causal contribution of spatial information.</p>
  </section>
</template>

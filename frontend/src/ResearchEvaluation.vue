<script setup lang="ts">
import { computed } from 'vue'
import { BookOpen, ChartNoAxesCombined, Database, ShieldCheck } from 'lucide-vue-next'
import { horizons, lowestError, spatialComparison } from './analytics'
import type { Metric } from './api'

const props = defineProps<{ metrics: Metric[] }>()
const primary = computed(() => spatialComparison(props.metrics,'finite_nonzero_targets'))
const xgbHorizons = computed(() => horizons.filter(h=>lowestError(props.metrics.filter(r=>r.horizon_minutes===h&&r.mask_policy==='finite_nonzero_targets'),'rmse_mph').includes('xgboost')))
const persistenceHorizons = computed(() => horizons.filter(h=>lowestError(props.metrics.filter(r=>r.horizon_minutes===h&&r.mask_policy==='all_finite_targets_including_zeros'),'mae_mph').includes('persistence')))
const describe = (value: number|null) => value===null?'Unavailable':`${Math.abs(value).toFixed(2)}% ${value>=0?'lower':'higher'} MAE`
</script>

<template>
  <section class="card mb-5"><h2><BookOpen /> Research question</h2><p class="mt-4 text-lg leading-relaxed text-cyan">To what extent does incorporating spatial road-network relationships improve multi-horizon traffic-speed forecasting compared with conventional and temporal-only forecasting approaches?</p></section>
  <div class="research-grid">
    <section class="card"><h2><Database /> Dataset and methodology</h2>
      <div class="network-summary mt-4"><div><span>METR-LA sensors</span><strong>207</strong></div><div><span>Five-minute timestamps</span><strong>34,272</strong></div></div>
      <p class="muted mt-3">Los Angeles County, March–June 2012. Chronological 70%/10%/20% splits, with targets contained in their respective partitions.</p>
      <div class="split-strip mt-4" aria-label="Chronological train validation and test splits"><span style="flex:70">Train · 23,990</span><span style="flex:10">Val · 3,427</span><span style="flex:20">Test · 6,855</span></div>
      <div class="method-flow mt-4"><div>12 observed steps<br><small>60 minutes</small></div><span>→</span><div>12 future steps<br><small>+15 / +30 / +60 min</small></div></div>
      <ul class="research-list mt-4"><li>Train-only per-sensor normalization; known time-of-day inputs and sensor identity.</li><li>Persistence, Historical Average, XGBoost, GRU-128 and DCGRU-64; identical frozen test origins, sensors and target masks.</li><li>DCGRU-64 uses a DCRNN-style direct forecast head. The original DCRNN architecture uses an autoregressive decoder.</li><li>MAE and RMSE in mph; primary finite nonzero targets and sensitivity including all finite zeros.</li></ul>
    </section>
    <section class="card"><h2><ChartNoAxesCombined /> Main findings</h2><p class="muted mt-1">Primary MAE · DCGRU relative to GRU</p>
      <div class="finding-grid mt-4"><div v-for="row in primary.rows" :key="row.horizon"><span>+{{ row.horizon }} min</span><strong :class="(row.improvement??0)<0?'text-amber':'text-teal'">{{ describe(row.improvement) }}</strong></div><div v-if="primary.aggregate"><span>Equal-horizon mean</span><strong :class="(primary.improvement??0)<0?'text-amber':'text-teal'">{{ describe(primary.improvement) }}</strong></div></div>
      <p v-if="!primary.rows.length" class="muted mt-3">Verified metrics are required to display the numerical comparison.</p>
      <ul class="research-list mt-4"><li>Graph-enabled performance varies by horizon; short-horizon results can favor temporal-only forecasting.</li><li v-if="xgbHorizons.length">XGBoost attains the lowest primary RMSE at {{ xgbHorizons.map(h=>`+${h} min`).join(' and ') }}.</li><li v-if="persistenceHorizons.length">Persistence attains the lowest zero-inclusive MAE at {{ persistenceHorizons.map(h=>`+${h} min`).join(', ') }}. Recorded-zero handling changes rankings.</li><li>Prediction errors vary across sensors, time and observed speed bands; published stratified results are exploratory.</li></ul>
    </section>
    <section class="card"><h2><ShieldCheck /> Limitations and responsible use</h2><ul class="research-list mt-4"><li>Recorded zeros include synchronized periods of uncertain meaning; both evaluation masks remain visible.</li><li>Single historical region and no external dataset validation. Overlapping windows and limited test dates constrain uncertainty estimates.</li><li>GRU and DCGRU differ structurally. No controlled graph-only ablation isolates the spatial contribution.</li><li>Training costs and hardware differ across approaches; recurrent models used Kaggle GPU training whereas XGBoost used local CPU.</li><li>Modern OSM geometry contextualizes 2012 measurements; sensor-to-road-segment associations have not been scientifically validated.</li><li>Aggregated sensor speeds do not track individuals. Results support research demonstration, without live traffic management, vehicle trajectories or causal operational claims.</li></ul></section>
    <section class="card"><h2><BookOpen /> Reproducibility and provenance</h2><ul class="research-list mt-4"><li>Historical forecasts retrieve frozen held-out prediction archives; no live model inference or traffic feed.</li><li>Dataset and adjacency: <a href="https://zenodo.org/records/5724362" target="_blank" rel="noopener noreferrer">METR-LA on Zenodo</a>. Sensor references and coordinates: <a href="https://github.com/liyaguang/DCRNN" target="_blank" rel="noopener noreferrer">DCRNN reference</a>.</li><li>Modern road geometry: <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">© OpenStreetMap contributors</a> (18 December 2026).</li><li>Coordinate CSV redistribution is unresolved; restoration from the pinned DCRNN source has been verified.</li><li>Frozen prediction archives: <a href="https://github.com/YathuPiraba/Capstone-Project_268513X/releases/tag/urbanflow-v1.0.0" target="_blank" rel="noopener noreferrer">urbanflow-v1.0.0</a> provides baseline, XGBoost and DCGRU predictions; GRU predictions are Git-tracked.</li><li>Independent unauthenticated downloads, clean-checkout restoration and offline operation of all four sections were verified. Complete historical retraining has not been independently demonstrated.</li><li>Repository README, <code>docs/experiments.md</code>, <code>docs/api.md</code> and <code>results/task08_comparison/</code> contain configurations, masks, hashes and reproduction instructions.</li></ul></section>
  </div>
</template>

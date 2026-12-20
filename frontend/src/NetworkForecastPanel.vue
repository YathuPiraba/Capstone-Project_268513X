<script setup lang="ts">
import type { NetworkForecast, Policy } from './api'
import type { evaluateNetwork, summarizePredictions } from './networkForecast'

defineProps<{
  pin: NetworkForecast
  modelLabel: string
  summary: ReturnType<typeof summarizePredictions>
  evaluation?: ReturnType<typeof evaluateNetwork>
  policy: Policy
}>()
const emit = defineEmits<{ clear: []; 'update:policy': [value: Policy] }>()
const time = (value: string) => value.replace('T', ' ')
const format = (value: number | null, precision = 2) => value === null ? 'Unavailable' : value.toFixed(precision)
</script>

<template>
  <section class="network-pin mb-3" aria-labelledby="network-pin-heading" data-testid="network-pin">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h3 id="network-pin-heading" class="text-sm font-semibold text-cyan">Pinned network forecast · {{ modelLabel }} · +{{ pin.horizon_minutes }} min</h3>
      <button type="button" class="text-xs" @click="emit('clear')">Clear network pin</button>
    </div>
    <p class="text-xs text-muted mt-1 tabular-nums">Origin {{ time(pin.origin_timestamp) }} · Target {{ time(pin.target_timestamp) }}</p>
    <div class="pin-statistics mt-2">
      <div><span>Predictions</span><strong data-testid="prediction-count">{{ summary.count }} / {{ pin.forecasts.length }}</strong></div>
      <div><span>Mean predicted speed</span><strong data-testid="prediction-mean">{{ format(summary.mean) }}<template v-if="summary.mean !== null"> mph</template></strong></div>
      <div><span>Higher / moderate / lower</span><strong>{{ summary.higher }} / {{ summary.moderate }} / {{ summary.lower }}</strong></div>
      <div><span>Predicted zeros</span><strong>{{ summary.zero }}</strong></div>
    </div>
    <p v-if="summary.negative || summary.above70" class="text-xs mt-2 text-amber" data-testid="out-of-range-counts">Out-of-range predictions: {{ summary.negative }} below 0 mph · {{ summary.above70 }} above 70 mph.</p>
    <div v-if="evaluation" class="border-t border-line mt-3 pt-3" data-testid="network-evaluation">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h3 class="text-sm font-semibold">Pinned forecast evaluation — one origin and one horizon</h3>
        <label class="min-w-0"><span class="sr-only">Pinned network evaluation policy</span>
          <select :value="policy" @change="emit('update:policy', ($event.target as HTMLSelectElement).value as Policy)">
            <option value="finite_nonzero_targets">Primary · finite, nonzero</option>
            <option value="all_finite_targets_including_zeros">Sensitivity · finite, including zeros</option>
          </select>
        </label>
      </div>
      <div class="pin-statistics mt-2">
        <div><span>Eligible targets</span><strong data-testid="network-eligible">{{ evaluation.eligible }}</strong></div>
        <div><span>Excluded targets</span><strong data-testid="network-excluded">{{ evaluation.excluded }}</strong></div>
        <div><span>Mean absolute error</span><strong data-testid="network-mae">{{ format(evaluation.mae, 3) }}<template v-if="evaluation.mae !== null"> mph</template></strong></div>
        <div><span>Root mean squared error</span><strong data-testid="network-rmse">{{ format(evaluation.rmse, 3) }}<template v-if="evaluation.rmse !== null"> mph</template></strong></div>
      </div>
      <p v-if="!evaluation.evaluated" class="text-xs text-muted mt-2">No eligible sensor forecasts with available predictions for this target.</p>
      <p v-else-if="evaluation.evaluated !== evaluation.eligible" class="text-xs text-muted mt-2">{{ evaluation.evaluated }} eligible targets have available predictions.</p>
      <p class="text-xs text-muted mt-2">Recorded-zero target meaning is uncertain. These errors measure this pinned case; the locked-test table reports the complete test set.</p>
    </div>
  </section>
</template>

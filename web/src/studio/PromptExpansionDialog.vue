<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { ref, watch, nextTick } from 'vue'
import {
  expansion,
  enhancing,
  enhancement,
  error,
  draft,
  progressText,
  cancelJob,
  cancelling,
} from './desk'
const emit = defineEmits<{ apply: [value: string, design: boolean] }>()
const dialog = ref<HTMLDialogElement>(),
  candidate = ref('')
watch([expansion, enhancing], async ([result, pending], [previous]) => {
  if (result && result !== previous) candidate.value = result.caption
  await nextTick()
  if (result || pending) {
    if (!dialog.value?.open) dialog.value?.showModal()
  } else dialog.value?.close()
})
function dismiss() {
  if (!enhancing.value) expansion.value = null
}
function apply(design = false) {
  const value = candidate.value.trim()
  if (!value) return
  emit('apply', value, design)
}
</script>
<template>
  <dialog
    ref="dialog"
    class="desk-expansion-dialog"
    aria-labelledby="expansion-heading"
    @cancel.prevent="dismiss"
  >
    <header>
      <h2 id="expansion-heading">Enhance prompt</h2>
      <span
        >Magic Prompt ·
        {{ draft.precision === 'speed' ? 'Speed · INT8 × BF16' : 'Quality · BF16' }}</span
      >
    </header>
    <div v-if="enhancing" class="desk-expansion-progress" role="status">
      <span class="spinner-border spinner-border-sm"></span>
      {{ enhancement?.position ? 'Queued · ' + enhancement.position : progressText }}
    </div>
    <template v-if="expansion">
      <p v-if="expansion.rate" class="desk-muted">
        {{ expansion.rate.toFixed(1) }} tokens/s during decode ·
        {{ expansion.elapsed.toFixed(1) }} s total
      </p>
      <label for="expanded-prompt">Expanded prompt</label>
      <textarea id="expanded-prompt" v-model="candidate" spellcheck="false" />
      <details>
        <summary>Original prompt</summary>
        <p>{{ expansion.original.prompt }}</p>
      </details>
      <p v-if="error" class="text-danger">{{ error }}</p>
    </template>
    <footer v-if="enhancing">
      <button
        class="desk-stop"
        :disabled="
          !enhancement ||
          !!cancelling ||
          enhancement.state === 'cancelling' ||
          enhancement.state === 'finalizing'
        "
        @click="enhancement && cancelJob(enhancement)"
      >
        Stop enhancement
      </button>
    </footer>
    <footer v-else>
      <button class="btn btn-secondary" :disabled="enhancing" @click="dismiss">Discard</button>
      <button
        v-if="expansion && candidate.trim().startsWith('{')"
        class="btn btn-secondary"
        @click="apply(true)"
      >
        Design layout
      </button>
      <button class="btn btn-primary" :disabled="enhancing || !candidate.trim()" @click="apply()">
        Use prompt
      </button>
    </footer>
  </dialog>
</template>

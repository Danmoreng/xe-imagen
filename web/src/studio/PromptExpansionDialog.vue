<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { useEditorStore } from './store/editor'
import { isJson } from './caption'
import { captionLayout } from './composition.js'
import { computed, ref, watch, nextTick } from 'vue'
import {
  canLayout,
  options,
  expansion,
  enhancing,
  enhancement,
  error,
  draft,
  progressText,
  cancelJob,
  cancelling,
} from './desk'
const emit = defineEmits<{ keep: [text: string]; apply: [value: string, design: boolean, align: boolean] }>()
const editor = useEditorStore()
const align = ref(true)
const dialog = ref<HTMLDialogElement>(),
  candidate = ref('')
watch([expansion, enhancing], async ([result, pending], [previous]) => {
  if (result && result !== previous) {
    candidate.value = result.caption
    align.value = true
  }
  await nextTick()
  if (result || pending) {
    if (!dialog.value?.open) dialog.value?.showModal()
  } else dialog.value?.close()
})
function dismiss() {
  if (!enhancing.value) expansion.value = null
}
const structured = computed(() => isJson(candidate.value))
const preview = computed(() => {
  if (!structured.value) return null
  try {
    const raw = JSON.parse(
      candidate.value
        .trim()
        .replace(/^\x60{3}(json)?\s*/i, '')
        .replace(/\x60{3}$/, ''),
    )
    const result = captionLayout(raw, draft.width, draft.height)
    return { scene: result.layout as import('./desk').Layout, suggested: result.suggested }
  } catch {
    return null
  }
})
const canAlign = computed(() => !!(options.value.grounding && draft.referenceIds.length &&
  preview.value?.scene.elements.length && canLayout.value))
function apply(design = false) {
  const value = candidate.value.trim()
  if (!value) return
  emit('apply', value, design, design && canAlign.value && align.value)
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
        {{ expansion.rate.toFixed(1) }} tokens/s during decode · {{ expansion.elapsed.toFixed(1) }} s
        total
      </p>
      <template v-if="preview">
        <p>{{ preview.scene.high_level_description }}</p>
        <strong
          >{{ preview.scene.elements.length }} objects · {{ preview.suggested }} suggested
          positions</strong
        >
        <label v-if="canAlign" class="match-reference">
          <input type="checkbox" v-model="align" /> Match boxes to the reference image{{ draft.referenceIds.length > 1 ? ' ' + (editor.backdropIndex + 1) : '' }}
        </label>
        <p v-if="draft.structured">
          Applying the layout replaces the scene. Using only the description keeps your current objects.
        </p>
      </template>
      <label for="expanded-prompt">{{ structured ? 'Layout JSON' : 'Expanded prompt' }}</label>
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
      <button v-if="preview && canLayout" class="btn btn-secondary" @click="emit('keep', candidate)">
        Use original JSON
      </button>
      <button v-if="expansion && structured && canLayout" class="btn btn-secondary" @click="apply(true)">
        Apply layout
      </button>
      <button class="btn btn-primary" :disabled="enhancing || !candidate.trim()" @click="apply()">
        {{ structured ? 'Use description only' : 'Use prompt' }}
      </button>
    </footer>
  </dialog>
</template>

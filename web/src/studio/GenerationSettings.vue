<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { computed } from 'vue'
import { draft, defaults, modelDefaults, activeModel, images, canEdit, cacheSupported,
  flux, hasStart, editingLayout, layout, selectedReferences } from './desk'
import { nearestSize } from './geometry.js'
import { moved } from './layoutEdit'
import { updatePictures } from './store/draft'
import Resolution from './Resolution.vue'
import Icon from '../components/AppIcon.vue'
import { storeToRefs } from 'pinia'
import { useEditorStore } from './store/editor'

const { canvas, batch } = storeToRefs(useEditorStore())
const matchedSize = computed(() => {
  const image = selectedReferences.value[0]
  return image && nearestSize(image.width, image.height, activeModel.value.max_side)
})
const sizes = [
  ['1:1', 1024, 1024],
  ['3:4', 768, 1024],
  ['4:3', 1024, 768],
  ['2:3', 832, 1248],
  ['3:2', 1248, 832],
  ['16:9', 1280, 720],
  ['9:16', 720, 1280],
  ['7:4', 1344, 768],
  ['4:7', 768, 1344],
] as const
const sizeIndex = computed(() =>
  sizes.findIndex(([, w, h]) => w * canvas.value.height === h * canvas.value.width)
)
function changeSize(e: Event) {
  const size = sizes[Number((e.target as HTMLSelectElement).value)]
  if (size) Object.assign(canvas.value, { width: size[1], height: size[2] })
}
function random() {
  draft.seed = String(crypto.getRandomValues(new BigUint64Array(1))[0])
}
function reset() {
  const { prompt, referenceIds, mode, structured, layoutEdit, init, model } = draft
  Object.assign(draft, defaults(), modelDefaults(model), { prompt, referenceIds, mode, structured, layoutEdit, init, model })
  batch.value = 1
}
</script>

<template>
  <small v-if="flux && editingLayout">FLUX uses the original and the source and target boxes. No cutouts are pasted.</small>
  <div v-if="!flux && editingLayout && draft.layoutEdit" class="edit-group">
    <template v-if="layout.elements.some(moved)">
      <strong
        >Automatic mask ·
        {{ draft.layoutEdit.copy ? 'New positions' : 'Old and new positions' }}</strong
      >
      <label
        ><input type="checkbox" v-model="draft.layoutEdit.keepDetails" /> Keep moved
        details</label
      >
      <small
        >Clear to redraw the masked areas from the layout. Areas outside the soft edge
        stay protected.</small
      >
    </template>
    <span v-else>No moved regions · the entire original will be edited.</span>
  </div>
  <div v-else-if="draft.referenceIds.length && !editingLayout" class="edit-group">
    <div class="edit-options">
      <label><input type="checkbox" :checked="draft.init" @change="updatePictures(draft.referenceIds, !draft.init)" /> Start from Picture 1</label>
      <label><input type="checkbox" v-model="draft.snapback" /> Pixel snapback</label>
      <button
        type="button"
        class="desk-text-button"
        v-if="matchedSize"
        :title="`Match Picture 1 at ${matchedSize.width} × ${matchedSize.height}`"
        @click="Object.assign(canvas, matchedSize)"
      >
        Match size
      </button>
    </div>
    <template v-if="draft.snapback">
      <div class="desk-param-row triples">
        <label class="desk-inline-field"
          ><span>Threshold</span
          ><input
            type="number"
            min="0"
            max="255"
            step="any"
            v-model.number="draft.threshold"
            required
        /></label>
        <label class="desk-inline-field"
          ><span>Blur</span
          ><input
            type="number"
            min="0"
            max="64"
            step="any"
            v-model.number="draft.blur"
            required
        /></label>
        <label class="desk-inline-field"
          ><span>Feather</span
          ><input
            type="number"
            min="0"
            max="512"
            step="any"
            v-model.number="draft.feather"
            required
        /></label>
      </div>
      <label><input type="checkbox" v-model="draft.shadeMatch" /> Match shades</label>
    </template>
  </div>
  <div class="desk-parameters">
    <div class="desk-section-title">
      <span>Parameters</span
      ><button type="button" class="desk-text-button" @click="reset">
        <Icon name="undo" />Reset to defaults
      </button>
    </div>
    <small v-if="flux">Up to 4096 × 4096 · Use Edit for reference-guided changes.</small>
    <small v-if="!canEdit">Text to image · Up to {{ activeModel.max_side }} px per side</small>
    <small v-if="draft.model === 'anima'">Euler · Simple · CFG 1</small>
    <div class="modes">
      <button
        v-for="m in ['quality', 'speed']"
        type="button"
        :key="m"
        :aria-pressed="draft.precision === m"
        @click="draft.precision = m"
      >
        <span>{{ m === 'quality' ? 'Quality' : 'Speed' }}</span>
        {{ m === 'quality' || (draft.model === 'anima' && (draft.scheduler !== 'simple' || draft.steps < 8 || draft.steps > 12)) ? 'BF16' : activeModel.speed_precision ?? 'INT8' }}
      </button>
    </div>
    <div class="desk-param-row first-row">
      <label class="desk-inline-field"
        ><span>Steps</span
        ><input
          type="number"
          required
          min="1"
          max="200"
          v-model.number="draft.steps"
          :disabled="draft.scheduler === 'custom'"
      /></label>
      <label
        class="desk-inline-field batch-field"
        title="Sequential jobs with incrementing seeds"
        ><span>Batch</span
        ><input type="number" required min="1" max="16" v-model.number="batch"
      /></label>
      <label class="desk-inline-field seed-field"
        ><span>Seed</span
        ><input
          id="seed"
          inputmode="numeric"
          pattern="[0-9]{1,20}"
          v-model="draft.seed"
          required
      /></label>
      <button
        type="button"
        class="desk-icon-button"
        title="Random seed"
        @click="random"
      >
        <Icon name="dice" />
      </button>
      <button
        type="button"
        class="desk-icon-button"
        title="Reuse last seed"
        :disabled="!images.length"
        @click="draft.seed = images[0].seed"
      >
        <Icon name="reuse" />
      </button>
    </div>
    <div class="desk-param-row dimensions-row">
      <label class="desk-inline-field"
        ><span>Width</span
        ><input
          type="number"
          v-model.number="canvas.width"
          min="256"
          :max="activeModel.max_side"
          step="16"
          required
      /></label>
      <button
        type="button"
        class="desk-icon-button"
        title="Swap dimensions"
        @click="[canvas.width, canvas.height] = [canvas.height, canvas.width]"
      >
        <Icon name="swap" />
      </button>
      <label class="desk-inline-field"
        ><span>Height</span
        ><input
          type="number"
          v-model.number="canvas.height"
          min="256"
          :max="activeModel.max_side"
          step="16"
          required
      /></label>
      <label class="desk-inline-field ratio-field"
        ><span>AR</span
        ><select aria-label="Aspect ratio" :value="sizeIndex" @change="changeSize">
          <option :value="-1" disabled>Custom</option>
          <option v-for="([ratio], i) in sizes" :key="ratio" :value="i">
            {{ ratio }}
          </option>
        </select></label
      >
    </div>
    <Resolution
      :limit="activeModel.max_side"
      :width="canvas.width"
      :height="canvas.height"
      @resize="(width, height) => Object.assign(canvas, { width, height })"
    />
    <div v-if="canEdit || activeModel.guidance" class="desk-param-row noise-row">
      <label class="desk-inline-field"
        ><span>Sampler</span
        ><select id="sampler" v-model="draft.sampler">
          <option v-for="s in activeModel.samplers" :key="s">{{ s }}</option>
        </select></label
      >
      <label class="desk-inline-field"
        ><span>Scheduler</span
        ><select id="scheduler" v-model="draft.scheduler">
          <option v-for="s in activeModel.schedulers" :key="s">{{ s }}</option>
        </select></label
      >
    </div>
    <label v-if="draft.scheduler === 'custom'" class="desk-inline-field"
      ><span>Custom sigmas</span><input v-model="draft.sigmas" id="sigmas" required
    /></label>
    <div class="desk-param-row noise-row">
      <label class="desk-inline-field"
        ><span>CFG</span
        ><input
          type="number"
          step="any"
          min="0"
          max="100"
          :disabled="!activeModel.guidance"
          v-model.number="draft.cfg"
          required
      /></label>
      <label class="desk-inline-field"
        ><span>Denoise</span
        ><input
          type="number"
          min="0.001"
          max="1"
          step="any"
          :disabled="!hasStart || draft.scheduler === 'custom'"
          :title="
            !hasStart
              ? 'Full denoise without a starting image'
              : draft.scheduler === 'custom'
                ? 'Controlled by custom sigmas'
                : undefined
          "
          v-model.number="draft.denoise"
          required
      /></label>
    </div>
    <label v-if="activeModel.adaptive_cache && draft.precision === 'speed'" class="desk-inline-field">
      <span>Adaptive cache</span>
      <select v-if="cacheSupported(draft)" id="adaptive-cache" v-model="draft.cacheThreshold">
        <option :value="0">Off</option>
        <option :value="0.073">Conservative · 0.073</option>
        <option :value="0.081">Balanced · 0.081</option>
        <option v-if="![0, 0.073, 0.081].includes(draft.cacheThreshold)" :value="draft.cacheThreshold">
          Custom · {{ draft.cacheThreshold }}
        </option>
      </select>
      <select v-else id="adaptive-cache" disabled title="Requires Create, Euler, ideogram4, CFG 1 and at least three steps">
        <option>Off · Unavailable</option>
      </select>
    </label>
    <small v-if="cacheSupported(draft) && draft.cacheThreshold">
      Experimental · Reuses transformer results and may change fine details.
    </small>
    <details v-if="activeModel.guidance" :open="!!draft.negative">
      <summary>Negative prompt</summary>
      <textarea
        class="form-control"
        rows="3"
        placeholder="Use CFG other than 1 or a CFG++ sampler"
        v-model="draft.negative"
      />
    </details>
  </div>
</template>

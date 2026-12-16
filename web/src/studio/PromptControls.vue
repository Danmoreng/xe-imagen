<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { ref } from 'vue'
import { isJson } from './caption'
import { draft, canLayout, canEdit, activeModel, options, gpuBlocked, connected,
  busy, uploading, expand, generate } from './desk'
import PicturePrompt from './PicturePrompt.vue'
import ReferencePanel from './ReferencePanel.vue'
import Icon from '../components/AppIcon.vue'
import { storeToRefs } from 'pinia'
import { useEditorStore } from './store/editor'

const session = useEditorStore()
const { prompt, rawCaption, batch, canUndo, canRedo } = storeToRefs(session)
const { commitPrompt, movePrompt } = session
const emit = defineEmits<{ json: [text?: string] }>()
function showJSON(text?: string) { emit('json', text) }
const picturePrompt = ref<InstanceType<typeof PicturePrompt>>()
function paste(e: ClipboardEvent) {
  const text = e.clipboardData?.getData('text/plain') || ''
  if (canLayout.value && isJson(text)) {
    e.preventDefault()
    showJSON(text)
  }
}
const promptHeight = ref(136)
function resizePrompt(height: number) {
  promptHeight.value = Math.max(116, Math.min(height, 640))
}
function dragPrompt(e: PointerEvent) {
  const grip = e.currentTarget as HTMLElement
  const start = promptHeight.value
  grip.setPointerCapture(e.pointerId)
  grip.onpointermove = ev => resizePrompt(start + ev.clientY - e.clientY)
  grip.onlostpointercapture = () => { grip.onpointermove = null }
}
function insertPicture(text: string) {
  picturePrompt.value?.insert(text)
}
</script>

<template>
  <div class="desk-prompt-toolbar">
    <label for="prompt">Prompt</label>
    <div class="desk-toolbar-actions">
      <button
        v-if="activeModel.caption !== 'none' && (options.magic_prompt || activeModel.caption === 'description')"
        type="button" class="desk-icon-button" aria-label="Enhance"
        :disabled="gpuBlocked || !connected || busy || uploading || !prompt.trim()"
        :title="activeModel.caption === 'description' ? 'Write a detailed caption with Qwen3-VL' : 'Enhance prompt with the local Ideogram adapter'"
        @click="expand"
      >
        <Icon name="sparkles" />
      </button>
      <button type="button" class="desk-icon-button" title="Previous prompt"
        aria-label="Previous prompt" :disabled="!canUndo" @click="movePrompt(false)">
        <Icon name="undo" />
      </button>
      <button type="button" class="desk-icon-button" title="Next prompt"
        aria-label="Next prompt" :disabled="!canRedo" @click="movePrompt(true)">
        <Icon name="redo" />
      </button>
    </div>
  </div>
  <button v-if="canLayout && rawCaption" type="button"
    class="btn btn-secondary" @click="showJSON()">Review saved JSON</button>
  <PicturePrompt :style="{ '--prompt-height': promptHeight + 'px' }" v-else-if="draft.referenceIds.length" ref="picturePrompt" v-model="prompt"
    @submit="generate(batch)" @commit="commitPrompt" @json="showJSON" />
  <textarea v-else :style="{ '--prompt-height': promptHeight + 'px' }" id="prompt" v-model="prompt" class="desk-prompt form-control"
    :placeholder="draft.mode === 'edit' ? 'Describe what to change and what to keep…' : 'Describe the image…'"
    :required="!draft.structured" @paste="paste" @blur="commitPrompt"
    @keydown.ctrl.enter.prevent="generate(batch)" />
  <div v-if="!rawCaption"
    class="prompt-grip" role="separator" aria-label="Resize prompt" tabindex="0"
    aria-orientation="horizontal" :aria-valuenow="Math.round(promptHeight)" aria-valuemin="116" aria-valuemax="640"
    @pointerdown.prevent="dragPrompt" @dblclick="promptHeight = 136"
    @keydown.up.prevent="resizePrompt(promptHeight - 32)"
    @keydown.down.prevent="resizePrompt(promptHeight + 32)" />
  <ReferencePanel v-if="canEdit" @insert="insertPicture" />
</template>

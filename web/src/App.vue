<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { nextTick, computed, ref, onMounted, onUnmounted, watch } from 'vue'
import PromptExpansionDialog from './studio/PromptExpansionDialog.vue'
import { expand, enhancing, expansion } from './studio/desk'
import { moved } from './studio/layoutEdit'
import Layout from './studio/Layout.vue'
import Resolution from './studio/Resolution.vue'
import DeskGallery from './studio/DeskGallery.vue'
import ImageViewer from './studio/ImageViewer.vue'
import ReferencePanel from './studio/ReferencePanel.vue'
import Icon from './components/AppIcon.vue'
import PicturePrompt from './studio/PicturePrompt.vue'
import { updatePictures } from './studio/pictureLabels'
import { readLayout } from './studio/schema.js'
import { captionLayout } from './studio/composition.js'
import {
  setup,
  editingLayout,
  cacheSupported,
  flux,
  activeModel,
  modelChoices,
  canLayout,
  canEdit,
  modelDefaults,
  modelProfile,
  chooseModel,
  hasStart,
  gpu,
  gpuBlocked,
  controlling,
  controlGpu,
  refreshGpu,
  draft,
  defaults,
  generate,
  busy,
  activeCount,
  capacity,
  running,
  waitingForGpu,
  recent,
  submitting,
  cancelJob,
  cancelling,
  progressText,
  stopPolling,
  status,
  queue,
  error,
  images,
  current,
  detected,
  locate,
  locating,
  groundId,
  groundJob,
  relating,
  relationJob,
  layoutSource,
  selectResult,
  options,
  connected,
  galleryReference,
  layout,
  uploading,
  media,
  confirmDelete,
  deletion,
  duration,
  selectedReferences,
  type ImageItem,
} from './studio/desk'

const routes = [
  ['/', 'studio', 'Generate'],
  ['/gallery', 'gallery', 'Gallery'],
] as const
const tab = ref(location.pathname === '/gallery' ? '/gallery' : '/')
const showResult = ref(false)
const canvasVisible = computed(() => canLayout.value && draft.structured && (!showResult.value || !current.value))
watch(() => current.value?.id, id => { showResult.value = !!id && !layoutSource.value?.imageId })
watch(() => draft.structured, () => { showResult.value = false })
const editorKey = ref(0)
const editor = ref<InstanceType<typeof Layout>>()
const picturePrompt = ref<InstanceType<typeof PicturePrompt>>()
const rawDialog = ref<HTMLDialogElement>()
const rawText = ref('')
const parseError = ref('')
const prompt = computed({
  get: () => draft.structured ? layout.value.high_level_description : draft.prompt,
  set: (text: string) => {
    if (draft.structured) layout.value.high_level_description = text
    else draft.prompt = text
  },
})
const isJson = (text: string) => /^\s*(\{|\x60{3})/.test(text)
function cleanJSON(text: string) {
  return text.trim().replace(/^\x60{3}(json)?\s*/i, '').replace(/\x60{3}$/, '').trim()
}
function parseScene(text: string) {
  const json = JSON.parse(cleanJSON(text))
  return captionLayout(json, canvas.value.width, canvas.value.height)
}
function showJSON(text?: string) {
  rawText.value = text ?? editor.value?.json ?? (isJson(draft.prompt) ? draft.prompt : '')
  parseError.value = ''
  rawDialog.value?.showModal()
}
function paste(e: ClipboardEvent) {
  const text = e.clipboardData?.getData('text/plain') || ''
  if (canLayout.value && isJson(text)) {
    e.preventDefault()
    showJSON(text)
  }
}
function importScene(text: string) {
  if (!canLayout.value) throw new Error('This model does not support layouts.')
  const result = parseScene(text)
  if (editor.value) editor.value.importCaption(text, result)
  else {
    layout.value = result.layout as typeof layout.value
    layoutSource.value = { prompt: text, width: draft.width, height: draft.height,
      suggested: result.suggested, edit: result.edit }
    draft.structured = true
  }
  go('/')
}
function keepCaption(text: string) {
  // Preserve the original caption path, including instruction captions without boxes.
  try {
    parseScene(text)
    commitPrompt()
    draft.prompt = cleanJSON(text)
    draft.width = canvas.value.width
    draft.height = canvas.value.height
    draft.structured = false
    commitPrompt()
    rawDialog.value?.close()
    expansion.value = null
  } catch (e) {
    if (expansion.value) error.value = String(e)
    else parseError.value = String(e)
  }
}
function applyJSON() {
  try {
    importScene(rawText.value)
    rawDialog.value?.close()
  } catch (e) { parseError.value = String(e) }
}
function startScene(tool?: 'obj' | 'text') {
  if (!draft.structured) {
    if (isJson(draft.prompt)) {
      try { importScene(draft.prompt) } catch { showJSON(draft.prompt); return }
    } else {
      layout.value = readLayout({ width: draft.width, height: draft.height, high_level_description: draft.prompt }) as typeof layout.value
      layoutSource.value = null
      draft.structured = true
    }
  }
  if (tool) nextTick(() => editor.value?.draw(tool))
}
function pauseScene() {
  commitPrompt()
  draft.prompt = layout.value.high_level_description
  draft.width = layout.value.width
  draft.height = layout.value.height
  draft.structured = false
  commitPrompt()
}
function switchModel(id: string) {
  if (id === draft.model) return
  const profile = modelProfile(id)
  if (profile.layout === 'none' && isJson(draft.prompt)) {
    try { draft.prompt = (parseScene(draft.prompt).layout as typeof layout.value).high_level_description }
    catch { draft.prompt = '' }
  }
  if (draft.referenceIds.length) updatePictures(profile.max_references ? draft.referenceIds : [], draft.init, id === 'flux3')
  chooseModel(id)
  promptHistory.value = [prompt.value]
  promptIndex.value = 0
}
const viewer = ref<ImageItem | null>(null),
  viewerImages = ref<ImageItem[]>([])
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
const batch = ref(1),
  panel = ref(Number(localStorage.getItem('imagen.panel')) || Math.min(540, Math.round(window.innerWidth * 0.44)))
const showQueue = ref(false)
const queueDialog = ref<HTMLDialogElement>()
watch(showQueue, open => {
  if (open) queueDialog.value?.showModal()
  else queueDialog.value?.close()
}, { flush: 'post' })
const historyLimit = ref(30)
const jobHistory = computed(() => {
  // Completed jobs outlive the server's short in-memory queue log.
  const saved = new Map(images.value.map((image) => [image.id, image]))
  const rows: { job?: (typeof recent.value)[number]; result?: ImageItem }[] = recent.value.map(
    (job) => {
      const result = saved.get(job.id)
      saved.delete(job.id)
      return { job, result }
    }
  )
  for (const result of saved.values()) {
    if (rows.length >= historyLimit.value) break
    rows.push({ result })
  }
  return { rows, total: recent.value.length + saved.size }
})
function viewResult(image: ImageItem, original = false) {
  selectResult(image, original)
  editorKey.value++
  // Undo must stay within the selected result.
  promptHistory.value = [draft.structured || isJson(image.recipe.prompt) ? prompt.value : image.recipe.prompt]
  promptIndex.value = 0
  commitPrompt()
  showQueue.value = false
}
function openJobLayout(image: ImageItem) {
  viewResult(image, true)
  go('/layout')
}
const index = computed(() => images.value.findIndex((i) => i.id === current.value?.id))
const canvas = computed(() => (draft.structured ? layout.value : draft))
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
function applyCaption(value: string, design = false) {
  if (!expansion.value) return
  commitPrompt()
  try {
    if (isJson(value)) {
      if (design) importScene(value)
      else {
        const description = (parseScene(value).layout as typeof layout.value).high_level_description
        if (!description) throw new Error('No description found. Apply the layout instead.')
        prompt.value = description
      }
    } else prompt.value = value
    expansion.value = null
    commitPrompt()
  } catch (e) { error.value = String(e) }
}
function random() {
  draft.seed = String(crypto.getRandomValues(new BigUint64Array(1))[0])
}
function go(path: string) {
  if (path === '/layout') {
    if (location.pathname === path) history.replaceState(null, '', '/')
    showResult.value = false
    path = '/'
    if (canLayout.value && !draft.structured && !detected.value) startScene()
  }
  if (path !== location.pathname) history.pushState(null, '', path)
  tab.value = path
  viewer.value = null
}
function pop() {
  go(location.pathname)
}
function openViewer(image: ImageItem, collection = images.value) {
  viewerImages.value = collection
  viewer.value = image
}
function designImage(image: ImageItem) {
  viewer.value = null
  if (image.hasLayout) {
    openJobLayout(image)
  } else if (layoutSource.value?.imageId === image.id) {
    draft.structured = true
    go('/layout')
  } else {
    viewResult(image, true)
    void locate(image)
  }
}
watch(detected, (result) => {
  if (result && canLayout.value) {
    showResult.value = false
    draft.structured = true
    go('/')
  }
})
function designPrompt() {
  const image = current.value
  if (
    !draft.structured &&
    options.value.grounding &&
    image &&
    !image.recipe.layout &&
    image.recipe.prompt === draft.prompt &&
    draft.prompt.trim().startsWith('{')
  )
    designImage(image)
  else go('/layout')
}
function reuseImage(image: ImageItem) {
  viewResult(image, true)
  go('/')
}
async function editImage(image: ImageItem, edit = true) {
  if (await galleryReference(image, edit)) go('/')
}
function reset() {
  const { prompt, referenceIds, mode, structured, layoutEdit, init, model } = draft
  Object.assign(draft, defaults(), modelDefaults(model), { prompt, referenceIds, mode, structured, layoutEdit, init, model })
  batch.value = 1
}
function drag(e: PointerEvent) {
  const el = e.currentTarget as HTMLElement
  el.setPointerCapture(e.pointerId)
  const origin = el.parentElement!.getBoundingClientRect().left
  el.onpointermove = (ev) =>
    (panel.value = Math.min(window.innerWidth * 0.62, Math.max(330, ev.clientX - origin)))
  el.onlostpointercapture = () => {
    el.onpointermove = null
    localStorage.setItem('imagen.panel', String(panel.value))
  }
}
const promptHistory = ref([prompt.value]),
  promptIndex = ref(0)
watch(() => draft.structured, () => {
  promptHistory.value = [prompt.value]
  promptIndex.value = 0
})
const canUndo = computed(
  () => promptIndex.value > 0 || prompt.value !== promptHistory.value[promptIndex.value]
)
const canRedo = computed(
  () =>
    promptIndex.value < promptHistory.value.length - 1 &&
    prompt.value === promptHistory.value[promptIndex.value]
)
function commitPrompt() {
  if (prompt.value === promptHistory.value[promptIndex.value]) return
  promptHistory.value = [
    ...promptHistory.value.slice(0, promptIndex.value + 1),
    prompt.value,
  ].slice(-50)
  promptIndex.value = promptHistory.value.length - 1
}
function undoPrompt() {
  commitPrompt()
  if (promptIndex.value > 0) prompt.value = promptHistory.value[--promptIndex.value] ?? ''
}
function redoPrompt() {
  if (canRedo.value) prompt.value = promptHistory.value[++promptIndex.value] ?? ''
}
function insertPicture(text: string) {
  picturePrompt.value?.insert(text)
}
const removeDialog = ref<HTMLDialogElement>()
watch(deletion, (item) => {
  if (item) removeDialog.value?.showModal()
  else removeDialog.value?.close()
})
async function remove() {
  try {
    await confirmDelete()
    viewer.value = null
  } catch (e) {
    error.value = String(e)
    deletion.value = null
  }
}
function warn(e: BeforeUnloadEvent) {
  if (submitting.value) {
    e.preventDefault()
    e.returnValue = true
  }
}
const gpuMenu = ref<HTMLDetailsElement>()
function closeGpuMenu(e: Event) {
  const menu = gpuMenu.value
  if (menu && !menu.contains(e.target as Node)) menu.open = false
}
const gib = (n: number) => (n / 2 ** 30).toFixed(2) + ' GiB'
let gpuTimer = 0
onMounted(() => {
  window.addEventListener('pointerdown', closeGpuMenu)
  window.addEventListener('popstate', pop)
  window.addEventListener('beforeunload', warn)
  void setup().then(() => {
    if (location.pathname === '/layout') go('/layout')
  })
  gpuTimer = window.setInterval(() => {
    if (!document.hidden && !controlling.value) void refreshGpu()
  }, 3000)
})
onUnmounted(() => {
  clearInterval(gpuTimer)
  stopPolling()
  window.removeEventListener('pointerdown', closeGpuMenu)
  window.removeEventListener('popstate', pop)
  window.removeEventListener('beforeunload', warn)
})
</script>
<template>
  <div class="studio-root" data-bs-theme="dark">
    <header class="top">
      <div class="brand">
        <svg viewBox="0 0 32 32" width="27" height="27" fill="currentColor">
          <path d="M0 0h14v20H0zm17 0h15v9H17zm0 12h15v20H17zM0 23h14v9H0z" /></svg
        >XE Imagen
      </div>
      <nav>
        <a
          v-for="[path, icon, label] in routes"
          :key="path"
          :href="path"
          :aria-current="tab === path ? 'page' : undefined"
          @click.prevent="go(path)"
        >
          <Icon :name="icon" />{{ label
          }}<span v-if="path === '/gallery' && images.length">{{ images.length }}</span>
        </a>
      </nav>
      <div class="studio-status">
        <div class="model">
          <span class="desk-dot" :class="{ online: connected }"></span>
          <select v-if="modelChoices.length > 1" id="image-model" :value="draft.model" aria-label="Model"
            @change="switchModel(($event.target as HTMLSelectElement).value)">
            <option v-for="id in modelChoices" :key="id" :value="id" :disabled="!options.models?.includes(id)">
              {{ modelProfile(id).label }}
            </option>
          </select>
          <span v-else>{{ activeModel.label }}</span>
        </div>

        <details
          v-if="gpu"
          class="gpu-controls"
          ref="gpuMenu"
          :open="gpu.sleeping || undefined"
          @keydown.esc="gpuMenu && (gpuMenu.open = false)"
        >
          <summary title="GPU memory and controls" aria-label="GPU memory and controls">
            <b>GPU</b
            ><span>{{
              controlling
                ? 'Updating…'
                : gpu.loading
                  ? 'Loading…'
                  : gpu.sleeping
                    ? 'Sleeping'
                    : gpu.resident_bytes
                      ? gib(gpu.resident_bytes)
                      : 'Unloaded'
            }}</span>
          </summary>
          <div class="gpu-menu island">
            <strong>GPU memory</strong>
            <p v-if="gpu.model && gpu.model !== 'none'">
              Resident · {{ modelProfile(gpu.model).label }}
            </p>
            <p>
              {{
                gpu.sleeping
                  ? 'GPU access paused'
                  : gpu.loading
                    ? 'Loading ' + gpu.loading
                    : gpu.busy
                      ? 'Working…'
                      : !gpu.resident_bytes
                        ? 'No weights loaded'
                        : (gpu.mode === 'none'
                            ? 'Qwen3-VL'
                            : gpu.mode === 'speed'
                              ? 'Speed'
                              : 'Quality') +
                          ' · ' +
                          gib(gpu.resident_bytes)
              }}
            </p>
            <dl>
              <dt>Image model &amp; workspace</dt>
              <dd>{{ gib(gpu.image_resident_bytes - gpu.encoder_resident_bytes) }}</dd>
              <dt>Prompt encoder</dt>
              <dd>{{ gib(gpu.encoder_resident_bytes) }}</dd>
              <dt>Qwen3-VL · Enhance / analysis</dt>
              <dd>{{ gib(gpu.magic_resident_bytes) }}</dd>
            </dl>
            <p v-if="gpu.last_error">{{ gpu.last_error }}</p>
            <p v-if="gpu.sleeping">Wake the engine to generate or enhance.</p>
            <p v-else>Unload to free weights until the next job. Sleep also blocks new jobs.</p>
            <p v-if="!gpu.isolated">The driver may retain some memory in this process.</p>
            <fieldset :disabled="busy || !!controlling || gpu.busy || queue.length > 0">
              <button
                v-if="gpu.sleeping"
                type="button"
                class="btn btn-primary"
                @click="controlGpu('wake')"
              >
                Wake
              </button>
              <template v-else>
                <button
                  v-if="options.persistent"
                  type="button"
                  class="btn btn-primary"
                  @click="controlGpu('load')"
                >
                  Load {{ draft.precision === 'speed' ? 'Speed' : 'Quality' }}
                </button>
                <button
                  type="button"
                  class="btn btn-secondary"
                  :disabled="!gpu.resident_bytes"
                  @click="controlGpu('unload')"
                >
                  Unload
                </button>
                <button type="button" class="btn btn-secondary" @click="controlGpu('sleep')">
                  Sleep
                </button>
              </template>
            </fieldset>
          </div>
        </details>
      </div>
    </header>
    <div class="desk-main" :class="{ 'is-gallery': tab === '/gallery' }">
      <div v-if="error" role="alert" class="desk-alert alert alert-danger">
        {{ error
        }}<button class="desk-icon-button" @click="error = ''"><Icon name="close" /></button>
      </div>
      <DeskGallery v-if="tab === '/gallery'" @view="openViewer" />
      <template v-else>
        <div
          class="desk-workspace"
          :style="{ '--panel-width': panel + 'px' }"
        >
          <section class="desk-controls island">
            <form id="generation-form" :style="{ '--prompt-height': promptHeight + 'px' }" @submit.prevent="generate(batch)">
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
                    aria-label="Previous prompt" :disabled="!canUndo" @click="undoPrompt">
                    <Icon name="undo" />
                  </button>
                  <button type="button" class="desk-icon-button" title="Next prompt"
                    aria-label="Next prompt" :disabled="!canRedo" @click="redoPrompt">
                    <Icon name="redo" />
                  </button>
                </div>
              </div>
              <button v-if="canLayout && !draft.structured && isJson(draft.prompt)" type="button"
                class="btn btn-secondary" @click="showJSON(draft.prompt)">Review saved JSON</button>
              <PicturePrompt v-else-if="draft.referenceIds.length" ref="picturePrompt" v-model="prompt"
                @submit="generate(batch)" @commit="commitPrompt" @json="showJSON" />
              <textarea v-else id="prompt" v-model="prompt" class="desk-prompt form-control"
                :placeholder="draft.mode === 'edit' ? 'Describe what to change and what to keep…' : 'Describe the image…'"
                :required="!draft.structured" @paste="paste" @blur="commitPrompt"
                @keydown.ctrl.enter.prevent="generate(batch)" />
              <div v-if="draft.structured || !canLayout || !isJson(draft.prompt)"
                class="prompt-grip" role="separator" aria-label="Resize prompt" tabindex="0"
                aria-orientation="horizontal" :aria-valuenow="Math.round(promptHeight)" aria-valuemin="116" aria-valuemax="640"
                @pointerdown.prevent="dragPrompt" @dblclick="promptHeight = 136"
                @keydown.up.prevent="resizePrompt(promptHeight - 32)"
                @keydown.down.prevent="resizePrompt(promptHeight + 32)" />
              <ReferencePanel v-if="canEdit" @insert="insertPicture" />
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
                    v-if="selectedReferences[0]"
                    @click="
                      Object.assign(canvas, {
                        width: selectedReferences[0].width,
                        height: selectedReferences[0].height,
                      })
                    "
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
            </form>
            <div id="composition-controls"></div>
            <div v-if="canLayout && draft.structured" class="scene-start">
              <button class="desk-text-button" @click="showJSON()">JSON</button>
              <button class="desk-text-button" @click="pauseScene">Set layout aside</button>
            </div>
            <div v-else-if="canLayout" class="scene-start">
              <strong>Objects</strong>
              <button class="desk-text-button" @click="startScene('obj')">+ Object</button>
              <button class="desk-text-button" @click="startScene('text')">+ Text</button>
              <button class="desk-text-button" @click="designPrompt">Layout tools</button>
              <button class="desk-text-button" @click="showJSON()">JSON</button>
              <button v-if="layout.elements.length || layoutSource || layout.background || layout.style !== 'none'"
                class="desk-text-button" @click="draft.structured = true">Resume layout</button>
            </div>
          </section>
          <div
            class="desk-splitter"
            role="separator"
            aria-label="Resize controls"
            tabindex="0"
            @pointerdown="drag"
            @keydown.left.prevent="panel = Math.max(330, panel - 20)"
            @keydown.right.prevent="panel += 20"
          ></div>
          <section class="desk-result island">
            <div class="desk-result-toolbar">
              <div id="canvas-tools" v-show="canvasVisible"></div>
              <span v-if="!canvasVisible" class="result-summary">
                <template v-if="current">{{ current.width }} × {{ current.height }} · {{ current.quantization }} · {{ duration(current.generationTime) }}</template>
                <template v-else>Preview · {{ canvas.width }} × {{ canvas.height }}</template>
              </span>
              <div v-if="current" class="desk-toolbar-actions">
                <button
                  v-if="canLayout && draft.structured"
                  class="desk-icon-button"
                  :title="canvasVisible ? 'Show result' : 'Show layout'"
                  :aria-label="canvasVisible ? 'Show result' : 'Show layout'"
                  @click="showResult = !showResult"
                >
                  <Icon :name="canvasVisible ? 'picture' : 'layout'" />
                </button>
                <button class="desk-icon-button" title="Open viewer" @click="openViewer(current)">
                  <Icon name="expand" />
                </button>
              </div>
            </div>
            <Layout v-if="canLayout && draft.structured" :key="editorKey" ref="editor" v-show="canvasVisible" @reveal="showResult = false" @apply="go('/')" />
            <div v-if="!canvasVisible" class="desk-preview">
              <button
                v-if="current"
                class="desk-preview-button"
                title="View image"
                @click="openViewer(current)"
              >
                <img id="image" :src="media(current)" :alt="current.prompt" />
              </button>
              <div v-else class="welcome">
                <h2>
                  {{
                    waitingForGpu
                      ? 'Waiting for GPU'
                      : busy
                        ? 'Rendering your image…'
                        : 'Your preview will appear here'
                  }}
                </h2>
                <button v-if="canLayout && !busy" class="desk-text-button" @click="go('/layout')">
                  Add a layout
                </button>
              </div>
            </div>
          </section>
        </div>
        <dialog ref="queueDialog" id="job-queue" class="desk-history-drawer island"
          aria-label="Jobs" @close="showQueue = false"
          @click.self="($event.clientX < queueDialog!.getBoundingClientRect().left) && (showQueue = false)">
          <div class="desk-section-title">
            <span>Server queue · {{ activeCount }} / {{ capacity }}</span>
            <button
              v-if="queue.length"
              class="desk-text-button"
              :disabled="!!cancelling"
              @click="cancelJob('pending')"
            >
              Clear pending
            </button>
            <button class="desk-icon-button" aria-label="Close queue" @click="showQueue = false">
              <Icon name="close" />
            </button>
          </div>
          <div v-if="!activeCount" class="queue-empty">No active jobs</div>
          <div v-for="job in running ? [running, ...queue] : queue" :key="job.id" class="desk-job">
            <span class="desk-job-status" :class="job.state">{{
              job.position ? '#' + job.position : job.state
            }}</span>
            <span class="desk-job-prompt"
              >{{ job.prompt }}
              <small
                >{{
                  job.mode === 'relate'
                    ? 'Link objects'
                    : job.mode === 'ground'
                      ? 'Locate regions'
                      : job.mode === 'magic'
                        ? 'Enhance · ' + job.decode_mode
                        : (job.model && job.model !== 'ideogram' ? modelProfile(job.model).label + ' · ' : '') + job.mode
                }}
                · {{ job.width }} × {{ job.height }} · Seed {{ job.seed }}</small
              >
              <small v-if="job.id === running?.id"
                >{{ progressText }} · {{ duration(job.elapsed_s) }}</small
              >
            </span>
            <button
              v-if="job.state === 'running' || job.state === 'queued'"
              class="desk-icon-button"
              :disabled="!!cancelling"
              :aria-label="job.position ? 'Remove job ' + job.position : 'Stop active job'"
              :title="job.position ? 'Remove from queue' : 'Stop active job'"
              @click="cancelJob(job)"
            >
              <Icon :name="job.position ? 'close' : 'stop'" />
            </button>
          </div>
          <template v-if="jobHistory.total">
            <div class="desk-section-title">Job history</div>
            <div
              v-for="{ job, result } in jobHistory.rows"
              :key="result?.id ?? job?.id"
              class="desk-job"
              :class="{ selected: result && current?.id === result.id }"
            >
              <template v-if="result">
                <button class="desk-job-select" @click="viewResult(result, true)">
                  <img :src="media(result, 'thumb')" width="44" height="44" loading="lazy" alt="" />
                  <span class="desk-job-prompt"
                    >{{ result.title }}
                    <small
                      >{{ result.quantization }} · {{ result.width }} × {{ result.height }} · Seed
                      {{ result.seed }} · {{ duration(result.generationTime) }}</small
                    >
                    <small v-if="result.referenceCacheHits">
                      Reference cache · {{ result.referenceCacheHits }} hits
                    </small>
                  </span>
                </button>
                <button class="desk-text-button" @click="viewResult(result, true)">View</button>
                <button v-if="canLayout && modelProfile(result.recipe.model).layout !== 'none'" class="desk-text-button" @click="openJobLayout(result)">Layout</button>
              </template>
              <template v-else-if="job">
                <span class="desk-job-status" :class="job.state">{{ job.state }}</span>
                <span class="desk-job-prompt"
                  >{{ job.prompt }}
                  <small
                    >{{ job.mode }} · Seed {{ job.seed
                    }}{{ job.elapsed_s ? ' · ' + duration(job.elapsed_s) : '' }}</small
                  >
                  <small v-if="job.error" class="text-danger">{{ job.error }}</small>
                </span>
                <a v-if="job.image" :href="job.image" target="_blank" rel="noopener">PNG</a>
              </template>
            </div>
            <button
              v-if="jobHistory.total > jobHistory.rows.length"
              class="desk-text-button"
              @click="historyLimit += 30"
            >
              Show older jobs
            </button>
          </template>
        </dialog>
        <footer class="desk-action-bar island">
          <button
            id="run"
            type="submit"
            form="generation-form"
            class="btn btn-primary desk-generate"
            :disabled="
              gpuBlocked ||
              !connected ||
              uploading ||
              enhancing ||
              !!relating ||
              submitting ||
              activeCount + batch > capacity
            "
          >
            <Icon name="play" />{{
              submitting
                ? 'Queueing…'
                : busy
                  ? 'Queue'
                  : draft.mode === 'edit'
                    ? 'Generate edit'
                    : 'Generate'
            }}{{ batch > 1 ? ' × ' + batch : '' }}
          </button>
          <button
            v-if="running"
            class="desk-stop"
            :disabled="!!cancelling || running.state !== 'running'"
            @click="running && cancelJob(running)"
          >
            <Icon name="stop" />{{ running.state === 'cancelling' ? 'Stopping…' : 'Stop' }}
          </button>
          <div class="desk-history-stepper">
            <button
              class="desk-icon-button"
              title="Previous result"
              :disabled="index < 0 || index >= images.length - 1"
              @click="viewResult(images[index + 1])"
            >
              <Icon name="left" />
            </button>
            <button class="desk-history-count" title="Open gallery" @click="go('/gallery')">
              {{ index < 0 ? 0 : images.length - index }} / {{ images.length }}
            </button>
            <button
              class="desk-icon-button"
              title="Next result"
              :disabled="index <= 0"
              @click="viewResult(images[index - 1])"
            >
              <Icon name="right" />
            </button>
          </div>
          <div v-if="busy" class="job-progress">
            <div id="status" role="status">
              <span>{{ connected ? progressText : 'Reconnecting…' }}</span>
              <span v-if="running">{{ duration(running.elapsed_s) }}</span>
            </div>
            <progress
              aria-label="Generation progress"
              :value="running?.progress.total ? running.progress.step : undefined"
              :max="running?.progress.total || 1"
            ></progress>
          </div>
          <span v-else id="status" role="status">{{ status }}</span>
          <button
            class="queue-toggle"
            :aria-expanded="showQueue"
            aria-controls="job-queue"
            aria-label="Server queue"
            @click="showQueue = !showQueue"
          >
            {{ queue.length ? queue.length + ' pending' : 'Jobs' }}
          </button>
        </footer>
      </template>
    </div>
    <div v-if="relating" class="locating" role="status">
      <span class="spinner-border spinner-border-sm"></span>
      Qwen3-VL ·
      {{ relationJob?.position ? 'Queued · ' + relationJob.position : 'Linking objects…' }}
      <button
        v-if="relationJob"
        class="btn btn-secondary"
        :disabled="!!cancelling"
        @click="cancelJob(relationJob)"
      >
        Stop
      </button>
    </div>
    <div v-if="locating || groundId" class="locating" role="status">
      <span class="spinner-border spinner-border-sm"></span>
      Finding regions ·
      {{
        groundJob?.position
          ? 'Queued · ' + groundJob.position
          : groundJob
            ? progressText
            : 'Preparing…'
      }}
      <button
        v-if="groundJob"
        class="btn btn-secondary"
        :disabled="!!cancelling"
        @click="cancelJob(groundJob)"
      >
        Stop
      </button>
    </div>
    <dialog v-if="canLayout" ref="rawDialog" class="desk-expansion-dialog" aria-label="Layout JSON">
      <h2>Layout JSON</h2>
      <p>Paste an XE layout or an Ideogram caption. Applying replaces the current layout.</p>
      <textarea aria-label="Layout JSON source" v-model="rawText" rows="14" spellcheck="false" />
      <p v-if="parseError" role="alert">{{ parseError }}</p>
      <footer>
        <button class="btn btn-secondary" @click="rawDialog?.close()">Cancel</button>
        <button class="btn btn-secondary" @click="keepCaption(rawText)">Use original JSON</button>
        <button class="btn btn-primary" @click="applyJSON">Apply layout</button>
      </footer>
    </dialog>
    <PromptExpansionDialog @apply="applyCaption" @keep="keepCaption" />
    <ImageViewer
      :image="viewer"
      :images="viewerImages"
      @close="viewer = null"
      @view="viewer = $event"
      @layout="designImage"
      @reuse="reuseImage"
      @edit="editImage"
      @reference="editImage($event, false)"
    />
    <dialog ref="removeDialog" class="remove-dialog island" @cancel="deletion = null">
      <h3>Remove from gallery?</h3>
      <p>This removes the image for everyone. The PNG and report stay on disk.</p>
      <div class="desk-toolbar-actions">
        <button class="btn btn-secondary" @click="deletion = null">Cancel</button
        ><button class="btn btn-danger" @click="remove">Remove</button>
      </div>
    </dialog>
  </div>
</template>

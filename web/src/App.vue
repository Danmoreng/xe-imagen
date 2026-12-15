<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { computed, ref, onMounted, onUnmounted, watch } from 'vue'
import PromptExpansionDialog from './studio/PromptExpansionDialog.vue'
import { expand, enhancing, expansion } from './studio/desk'
import { moved } from './studio/layoutEdit'
import Layout from './studio/Layout.vue'
import Resolution from './studio/Resolution.vue'
import DeskGallery from './studio/DeskGallery.vue'
import ImageViewer from './studio/ImageViewer.vue'
import ImageActions from './studio/ImageActions.vue'
import ReferencePanel from './studio/ReferencePanel.vue'
import Icon from './components/AppIcon.vue'
import Train from './studio/Train.vue'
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
  library,
  canImport,
  importBrowser,
  importing,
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
  ['/layout', 'layout', 'Layout'],
  ['/gallery', 'gallery', 'Gallery'],
] as const
const visibleRoutes = computed(() => routes.filter(([path]) => path !== '/layout' || canLayout.value))
const tab = ref(location.pathname)
watch(canLayout, (allowed) => {
  if (!allowed && tab.value === '/layout') go('/')
})
const viewer = ref<ImageItem | null>(null),
  viewerImages = ref<ImageItem[]>([])
const count = ref(0),
  promptField = ref<HTMLTextAreaElement>(),
  promptExpanded = ref(false),
  starter = ref('')
const batch = ref(1),
  panel = ref(Number(localStorage.getItem('imagen.panel')) || 540)
const showQueue = ref(false)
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
  // Undo must stay within the selected result.
  promptHistory.value = [image.recipe.prompt]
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
  Object.assign(draft, expansion.value.original, { prompt: value, structured: false })
  expansion.value = null
  commitPrompt()
  go(design ? '/layout' : '/')
}
function random() {
  draft.seed = String(crypto.getRandomValues(new BigUint64Array(1))[0])
}
function go(path: string) {
  if (path === '/layout' && !canLayout.value) {
    history.replaceState(null, '', '/')
    path = '/'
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
    layoutSource.value.prompt = draft.prompt.trim()
    go('/layout')
  } else {
    viewResult(image, true)
    void locate(image)
  }
}
watch(detected, (result) => {
  if (result) go('/layout')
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
const examples = [
  {
    label: 'Watercolor · Island train',
    size: [1152, 768],
    prompt: 'A red local train crosses a stone bridge over a turquoise sea. White houses climb a sunlit island, tiny fishing boats below, billowing summer clouds, hand-painted watercolor illustration, fine ink lines, textured paper.',
  },
  {
    label: 'Alpine landscape',
    size: [1344, 768],
    prompt:
      'A natural landscape photograph of a quiet alpine lake at sunrise, pale mist drifting across still water, rugged mountains reflected in the lake, detailed rocks and grasses in the foreground, soft warm light on distant peaks, realistic colors, subtle atmospheric haze, photographed on a full-frame camera with a 35mm lens, no people.',
  },
  {
    label: 'Fashion · Studio',
    size: [768, 1024],
    prompt:
      'An editorial fashion photograph of an adult woman in a sculptural black silk jacket, waist-up portrait in a charcoal photography studio, soft directional key light and a narrow rim light, natural skin texture, subtle makeup, relaxed confident expression, realistic fabric folds, photographed on a full-frame camera with an 85mm lens, refined neutral color grading.',
  },
  {
    label: 'Fashion · Neon rain',
    size: [768, 1024],
    prompt:
      'A photorealistic editorial close-up portrait of an adult man wearing a tailored dark coat on a rainy city street at night, red and blue neon reflections in the background, natural skin pores, soft droplets on the fabric, shallow depth of field, believable street lighting, photographed with an 85mm portrait lens, subtle film grain.',
  },
]
const promptHistory = ref([draft.prompt]),
  promptIndex = ref(0)
const canUndo = computed(
  () => promptIndex.value > 0 || draft.prompt !== promptHistory.value[promptIndex.value]
)
const canRedo = computed(
  () =>
    promptIndex.value < promptHistory.value.length - 1 &&
    draft.prompt === promptHistory.value[promptIndex.value]
)
function commitPrompt() {
  if (draft.prompt === promptHistory.value[promptIndex.value]) return
  promptHistory.value = [
    ...promptHistory.value.slice(0, promptIndex.value + 1),
    draft.prompt,
  ].slice(-50)
  promptIndex.value = promptHistory.value.length - 1
}
function undoPrompt() {
  commitPrompt()
  if (promptIndex.value > 0) draft.prompt = promptHistory.value[--promptIndex.value] ?? ''
}
function redoPrompt() {
  if (canRedo.value) draft.prompt = promptHistory.value[++promptIndex.value] ?? ''
}
function chooseExample() {
  const example = examples.find((e) => e.label === starter.value)
  if (example) {
    commitPrompt()
    draft.prompt = example.prompt
    draft.structured = false
    ;[draft.width, draft.height] = example.size
    draft.mode = 'generate'
    draft.referenceIds = []
    commitPrompt()
  }
  starter.value = ''
}
function insertPicture(text: string) {
  if (draft.structured) {
    layout.value.high_level_description += ' ' + text
    return
  }
  const field = promptField.value,
    start = field?.selectionStart ?? draft.prompt.length,
    end = field?.selectionEnd ?? start
  commitPrompt()
  draft.prompt = draft.prompt.slice(0, start) + text + draft.prompt.slice(end)
  commitPrompt()
  requestAnimationFrame(() => {
    field?.focus()
    field?.setSelectionRange(start + text.length, start + text.length)
  })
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
  setup()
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
          v-for="[path, icon, label] in visibleRoutes"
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
          <span class="desk-dot" :class="{ online: connected }"></span>{{ activeModel.label }}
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
      <Layout v-if="canLayout && tab === '/layout'" @apply="go('/')" />
      <template v-else-if="tab === '/gallery'">
        <div class="gallery-title">
          <strong>Gallery · {{ count }}</strong>
          <button
            v-if="canImport"
            class="desk-text-button"
            :disabled="importing"
            @click="importBrowser"
          >
            {{ importing ? 'Importing…' : 'Import browser data' }}
          </button>
          <span
            >Shared library<template v-if="library.semantic">
              · EmbeddingGemma 2 · {{ library.indexed }}/{{ images.length }} indexed<template
                v-if="library.failed"
              >
                · {{ library.failed }} failed</template
              ></template
            ></span
          >
        </div>
        <DeskGallery
          @count="count = $event"
          @view="openViewer"
          @layout="designImage"
          @reuse="reuseImage"
          @edit="editImage"
        />
      </template>
      <template v-else>
        <div
          class="desk-workspace"
          :class="{ 'prompt-expanded': promptExpanded }"
          :style="{ '--panel-width': panel + 'px' }"
        >
          <section class="desk-controls island">
            <form id="generation-form" @submit.prevent="generate(batch)">
              <div class="desk-prompt-toolbar">
                <label for="prompt">{{ draft.structured ? 'Layout' : 'Prompt' }}</label>
                <div class="desk-toolbar-actions">
                  <button v-if="canLayout" type="button" class="desk-enhance-button" @click="designPrompt">
                    <Icon name="layout" />{{ draft.structured ? 'Edit layout' : 'Design layout' }}
                  </button>
                  <template v-if="!draft.structured">
                    <button
                      v-if="activeModel.caption !== 'none' && (options.magic_prompt || activeModel.caption === 'description')"
                      type="button"
                      class="desk-enhance-button"
                      :disabled="
                        gpuBlocked || !connected || busy || uploading || !draft.prompt.trim()
                      "
                      :title="activeModel.caption === 'description' ? 'Write a detailed caption with Qwen3-VL' : 'Enhance prompt with the local Ideogram adapter'"
                      @click="expand"
                    >
                      <Icon name="sparkles" />Enhance
                    </button>
                    <select
                      class="examples"
                      aria-label="Example prompt"
                      v-model="starter"
                      @change="chooseExample"
                    >
                      <option value="">Examples</option>
                      <option v-for="e in examples" :key="e.label">{{ e.label }}</option>
                    </select>
                    <button
                      type="button"
                      class="desk-icon-button"
                      title="Previous prompt"
                      :disabled="!canUndo"
                      @click="undoPrompt"
                    >
                      <Icon name="undo" />
                    </button>
                    <button
                      type="button"
                      class="desk-icon-button"
                      title="Next prompt"
                      :disabled="!canRedo"
                      @click="redoPrompt"
                    >
                      <Icon name="redo" />
                    </button>
                  </template>
                  <button
                    v-else
                    type="button"
                    class="desk-text-button"
                    @click="draft.structured = false"
                  >
                    Return to text
                  </button>
                  <button
                    type="button"
                    class="desk-icon-button"
                    title="Expand prompt"
                    @click="promptExpanded = !promptExpanded"
                  >
                    <Icon :name="promptExpanded ? 'shrink' : 'expand'" />
                  </button>
                </div>
              </div>
              <textarea
                v-if="!draft.structured"
                id="prompt"
                ref="promptField"
                v-model="draft.prompt"
                class="desk-prompt form-control"
                :placeholder="
                  draft.mode === 'edit'
                    ? 'Describe what to change and what to keep…'
                    : 'Describe the image…'
                "
                required
                @blur="commitPrompt"
                @keydown.ctrl.enter.prevent="generate(batch)"
              ></textarea>
              <template v-else>
                <textarea
                  id="prompt"
                  class="desk-prompt form-control"
                  v-model="layout.high_level_description"
                  placeholder="Describe the scene…"
                />
                <div class="chips">
                  <button
                    v-for="(r, i) in layout.elements"
                    type="button"
                    :key="i"
                    @click="go('/layout')"
                  >
                    {{ i + 1 }} · {{ r.type === 'text' ? r.text : r.desc || 'Object' }}
                  </button>
                </div>
              </template>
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
                  <label><input type="checkbox" v-model="draft.init" /> Start from Picture 1</label>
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
                <label class="desk-inline-field" v-if="modelChoices.length > 1">
                  <span>Model</span>
                  <select id="image-model" :value="draft.model"
                    @change="chooseModel(($event.target as HTMLSelectElement).value)">
                    <option v-for="id in modelChoices" :key="id" :value="id" :disabled="!options.models?.includes(id)">
                      {{ modelProfile(id).label }}
                    </option>
                  </select>
                </label>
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
              <span v-if="current"
                >{{ current.width }} × {{ current.height }} · {{ current.quantization }} ·
                {{ duration(current.generationTime) }}</span
              >
              <span v-else>Preview · {{ canvas.width }} × {{ canvas.height }}</span>
              <div v-if="current" class="desk-toolbar-actions">
                <ImageActions
                  :image="current"
                  @layout="designImage"
                  @reuse="reuseImage"
                  @edit="editImage"
                />
                <button class="desk-icon-button" title="Open viewer" @click="openViewer(current)">
                  <Icon name="expand" />
                </button>
              </div>
            </div>
            <div class="desk-preview">
              <button
                v-if="current"
                class="desk-preview-button"
                title="View image"
                @click="openViewer(current)"
              >
                <img id="image" :src="media(current)" :alt="current.prompt" />
              </button>
              <div v-else class="welcome">
                <button v-if="canLayout" @click="go('/layout')" aria-label="Open layout editor" class="sample">
                  <div class="poster">
                    <strong>NACHTZUG</strong><span>BERLIN 22:15</span><Train />
                  </div>
                </button>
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
                  Open layout editor ↗
                </button>
              </div>
            </div>
            <div v-if="images.length" class="filmstrip">
              <button
                v-for="i in images.slice(0, 30)"
                :key="i.id"
                :aria-pressed="current?.id === i.id"
                :title="i.title"
                @click="viewResult(i)"
              >
                <img :src="media(i, 'thumb')" loading="lazy" :alt="i.title" />
              </button>
            </div>
          </section>
        </div>
        <aside
          v-if="showQueue"
          id="job-queue"
          class="desk-history-drawer island"
          aria-label="Server queue"
        >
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
        </aside>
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
          <button
            class="queue-toggle"
            :aria-expanded="showQueue"
            aria-controls="job-queue"
            aria-label="Server queue"
            @click="showQueue = !showQueue"
          >
            {{ queue.length ? queue.length + ' pending' : 'Jobs' }}
          </button>
          <div v-if="!busy" class="desk-history-stepper">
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
          <span v-if="current && !busy" class="result-seed">Seed {{ current.seed }}</span>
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
    <PromptExpansionDialog @apply="applyCaption" />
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

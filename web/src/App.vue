<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { mount, route } from './studio/mount'
import { nextTick, computed, ref, onMounted, onUnmounted, watch } from 'vue'
import PromptExpansionDialog from './studio/PromptExpansionDialog.vue'
import { enhancing, expansion } from './studio/desk'
import { isJson } from './studio/caption'
import Layout from './studio/Layout.vue'
import DeskGallery from './studio/DeskGallery.vue'
import ImageViewer from './studio/ImageViewer.vue'
import JobsDrawer from './studio/JobsDrawer.vue'
import GenerationSettings from './studio/GenerationSettings.vue'
import PromptControls from './studio/PromptControls.vue'
import Icon from './components/AppIcon.vue'
import { bindPictures, renderPictures } from './studio/pictureLabels'
import { storeToRefs } from 'pinia'
import { useEditorStore } from './studio/store/editor'
import { originalJSON, parked } from './studio/store/draft'
import { isCaption, selectedReferences, referenceMedia } from './studio/store/gallery'
import { matchReference } from './studio/store/queue'
import { captionLayout } from './studio/composition.js'
import {
  setup,
  activeModel,
  modelChoices,
  canLayout,
  modelProfile,
  chooseModel,
  gpu,
  gpuBlocked,
  controlling,
  controlGpu,
  refreshGpu,
  draft,
  generate,
  busy,
  activeCount,
  capacity,
  running,
  waitingForGpu,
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
  type ImageItem,
} from './studio/desk'

const routes = [
  ['/', 'studio', 'Generate'],
  ['/gallery', 'gallery', 'Gallery'],
] as const
const tab = ref(route() === '/gallery' ? '/gallery' : '/')
const session = useEditorStore()
const { prompt, canvas, showResult, batch, rawCaption, backdropIndex, hideBackdrop } = storeToRefs(session)
const { commitPrompt, pauseScene, resetHistory } = session
const backdrop = computed(() => selectedReferences.value[backdropIndex.value])
const previewReference = computed(() => !draft.structured && (!showResult.value || !current.value) && backdrop.value)
watch([() => draft.referenceIds.join(','), () => draft.mode, () => draft.init], () => {
  if (draft.referenceIds.length) showResult.value = false
})
const canvasVisible = computed(() => canLayout.value && draft.structured && (!showResult.value || !current.value))
watch(() => current.value?.id, id => { showResult.value = !!id && !layoutSource.value?.imageId })
watch(() => draft.structured, () => { showResult.value = false })
const editorKey = ref(0)
const editor = ref<InstanceType<typeof Layout>>()
const rawDialog = ref<HTMLDialogElement>()
const rawText = ref('')
const parseError = ref('')
function cleanJSON(text: string) {
  return text.trim().replace(/^\x60{3}(json)?\s*/i, '').replace(/\x60{3}$/, '').trim()
}
function parseScene(text: string) {
  const json = JSON.parse(cleanJSON(text))
  return captionLayout(json, canvas.value.width, canvas.value.height)
}
function showJSON(text?: string) {
  rawText.value = text ?? editor.value?.json ?? (isJson(draft.prompt) ? renderPictures(draft.prompt, draft) : '')
  parseError.value = ''
  rawDialog.value?.showModal()
}
function importScene(text: string) {
  if (!canLayout.value) throw new Error('This model does not support layouts.')
  const result = parseScene(text)
  if (editor.value) editor.value.importCaption(text, result)
  else {
    session.installScene(result.layout as typeof layout.value, {
      prompt: text, width: draft.width, height: draft.height,
      suggested: result.suggested, edit: result.edit,
    })
  }
  go('/')
}
function keepCaption(text: string) {
  // Preserve the original caption path, including instruction captions without boxes.
  try {
    parseScene(text)
    commitPrompt()
    if (draft.structured) parked.value = true
    originalJSON.value = true
    draft.prompt = bindPictures(cleanJSON(text), draft)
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
  if (!draft.structured && (rawCaption.value || isCaption(draft.prompt))) {
    try { importScene(draft.prompt) } catch { showJSON(); return }
  } else session.openScene()
  if (tool) nextTick(() => editor.value?.draw(tool))
}
function switchModel(id: string) {
  if (id === draft.model) return
  const profile = modelProfile(id)
  if (profile.layout === 'none' && originalJSON.value) {
    originalJSON.value = false
    try { draft.prompt = (parseScene(draft.prompt).layout as typeof layout.value).high_level_description }
    catch { draft.prompt = '' }
  }
  chooseModel(id)
  session.resetPrompt()
}
const viewer = ref<ImageItem | null>(null),
  viewerImages = ref<ImageItem[]>([])
const panel = ref(Number(localStorage.getItem('imagen.panel')) || Math.min(540, Math.round(window.innerWidth * 0.44)))
const showQueue = ref(false)
function viewResult(image: ImageItem, original = false) {
  selectResult(image, original)
  editorKey.value++
  resetHistory()
  showQueue.value = false
}
function openJobLayout(image: ImageItem) {
  viewResult(image, true)
  go('/layout')
}
const index = computed(() => images.value.findIndex((i) => i.id === current.value?.id))
function applyCaption(value: string, design = false, align = false) {
  if (!expansion.value) return
  commitPrompt()
  try {
    if (isJson(value)) {
      if (design) {
        importScene(value)
        session.sourceIndex = -1
        hideBackdrop.value = false
        if (align && backdrop.value) void matchReference(backdrop.value)
      } else {
        const description = (parseScene(value).layout as typeof layout.value).high_level_description
        if (!description) throw new Error('No description found. Apply the layout instead.')
        prompt.value = bindPictures(description, draft)
      }
    } else prompt.value = bindPictures(value, draft)
    expansion.value = null
    commitPrompt()
  } catch (e) { error.value = String(e) }
}
function go(path: string) {
  if (path === '/layout') {
    if (route() === path) history.replaceState(null, '', mount + '/')
    showResult.value = false
    path = '/'
    if (canLayout.value && !draft.structured && !detected.value) startScene()
  }
  if (path !== route()) history.pushState(null, '', mount + path)
  tab.value = path
  if (mount && window.parent !== window) window.parent.postMessage({ studioPage: path }, location.origin)
  viewer.value = null
}
function navigate(event: MessageEvent) {
  if (!mount || window.parent === window || event.origin !== location.origin || event.source !== window.parent) return
  const path = event.data?.studioPage
  if (path === '/' || path === '/gallery') {
    history.replaceState(null, '', mount + path)
    go(path)
  }
}
function pop() {
  go(route())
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
    !draft.structured && !parked.value && !draft.referenceIds.length &&
    options.value.grounding &&
    image &&
    !image.recipe.layout &&
    image.recipe.prompt === renderPictures(draft.prompt, draft) &&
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
  if (await galleryReference(image, edit)) {
    showResult.value = false
    if (edit) resetHistory()
    go('/')
  }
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
  window.addEventListener('message', navigate)
  window.addEventListener('popstate', pop)
  window.addEventListener('beforeunload', warn)
  void setup().then(() => {
    resetHistory()
    if (route() === '/layout') go('/layout')
  })
  gpuTimer = window.setInterval(() => {
    if (!document.hidden && !controlling.value) void refreshGpu()
  }, 3000)
})
onUnmounted(() => {
  clearInterval(gpuTimer)
  stopPolling()
  window.removeEventListener('pointerdown', closeGpuMenu)
  window.removeEventListener('message', navigate)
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
          :href="mount + path"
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
            <form id="generation-form" @submit.prevent="generate(batch)">
              <PromptControls @json="showJSON" />
              <GenerationSettings />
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
              <button v-if="parked"
                class="desk-text-button" @click="startScene()">Resume layout</button>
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
              <select v-if="previewReference && draft.referenceIds.length > 1" v-model.number="backdropIndex"
                aria-label="Preview reference" class="backdrop-select">
                <option v-for="(r, i) in selectedReferences" :key="draft.referenceIds[i]" :disabled="!r" :value="i">Reference {{ i + 1 }}</option>
              </select>
              <span v-else-if="previewReference" class="result-summary">Reference {{ backdropIndex + 1 }} · {{ previewReference.width }} × {{ previewReference.height }}</span>
              <span v-else-if="!canvasVisible" class="result-summary">
                <template v-if="current">{{ current.width }} × {{ current.height }} · {{ current.quantization }} · {{ duration(current.generationTime) }}</template>
                <template v-else>Preview · {{ canvas.width }} × {{ canvas.height }}</template>
              </span>
              <div v-if="current" class="desk-toolbar-actions">
                <button
                  v-if="(canLayout && draft.structured) || backdrop"
                  class="desk-icon-button"
                  :title="canvasVisible || previewReference ? 'Show result' : draft.structured ? 'Show layout' : 'Show reference'"
                  :aria-label="canvasVisible || previewReference ? 'Show result' : draft.structured ? 'Show layout' : 'Show reference'"
                  @click="showResult = !showResult"
                >
                  <Icon :name="canvasVisible || previewReference ? 'picture' : 'layout'" />
                </button>
                <button v-if="!previewReference" class="desk-icon-button" title="Open viewer" @click="openViewer(current)">
                  <Icon name="expand" />
                </button>
              </div>
            </div>
            <Layout v-if="canLayout && draft.structured" :key="editorKey" ref="editor" v-show="canvasVisible" @reveal="showResult = false" @apply="go('/')" />
            <div v-if="!canvasVisible" class="desk-preview">
              <img v-if="previewReference" :src="referenceMedia(previewReference)" alt="Reference preview" />
              <button
                v-else-if="current"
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
        <JobsDrawer v-model="showQueue" @view="viewResult($event, true)" @layout="openJobLayout" />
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
      <h3>Delete image permanently?</h3>
      <p>This deletes the image, its prompt, settings, generation report and thumbnail from this server for everyone. Uploaded references are kept.</p>
      <div class="desk-toolbar-actions">
        <button class="btn btn-secondary" @click="deletion = null">Cancel</button
        ><button class="btn btn-danger" @click="remove">Delete permanently</button>
      </div>
    </dialog>
  </div>
</template>

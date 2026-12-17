<script setup lang="ts">
import { computed, ref, onMounted, onUnmounted, watch, nextTick } from 'vue'
import {
  layout as doc,
  draft,
  flux,
  options,
  relating,
  layoutSource,
  error,
  guide,
  setGuide,
  useLayout,
  current,
  locate,
  detected,
  images,
  media,
  selectedReferences,
  referenceMedia,
  editOriginal,
  createMode,
  type Layout,
  type Region,
} from './desk'
import { matchReference } from './store/queue'
import { updatePictures } from './store/draft'
import { bindLayout, renderLayout, sourceNumber } from './pictureLabels'
import { useEditorStore } from './store/editor'
import { storeToRefs } from 'pinia'
import { readLayout, encodeLayout } from './schema.js'

import { applyDetections, composite } from './cutouts'
import { moved, preferDetails, previewMask } from './layoutEdit'
import { captionLayout } from './composition.js'
import { transform, drawBox } from './geometry.js'
import poster from '../../../tools/imagegen/poster.json'
import ActionMenu from './ActionMenu.vue'
import Icon from '../components/AppIcon.vue'
import Train from './Train.vue'
import SceneControls from './SceneControls.vue'
import ObjectInspector from './ObjectInspector.vue'

const emit = defineEmits<{ apply: []; reveal: [] }>()
const session = useEditorStore()
const { selected, region, tool, grid, snap, undo, redo, sourceIndex, backdropIndex, hideBackdrop, adjusting, maskOverride } = storeToRefs(session)
const { snapshot: past, record: remember, finish, change, moveLayout, duplicate, remove } = session
const guideOpacity = ref(70)
const paper = ref<HTMLElement>(),
  importInput = ref<HTMLInputElement>(),
  guideInput = ref<HTMLInputElement>()
const filename = ref('layout.json')
const file = computed(
  () =>
    filename.value
      .replace(/\.json$/i, '')
      .replace(/[^a-zA-Z0-9_-]/g, '_')
      .replace(/^-+/, '')
      .slice(0, 84) || 'layout'
)
const json = computed(() => encodeLayout(renderLayout(doc.value, draft), flux.value, !!layoutSource.value?.copy))
const trace = () => current.value && setGuide(media(current.value))
const tools = [
  ['select', 'Select'],
  ['text', 'Text'],
  ['obj', 'Object'],
] as const
const handles = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']
const source = computed(() => {
  const saved = layoutSource.value?.referenceId
  const ref = selectedReferences.value[0]
  if (saved && ref?.id === saved) return ref
  return images.value.find((i) => i.id === layoutSource.value?.imageId)
})
// Source coordinates are independent of the target canvas. Choosing a
// reference here never reorders the images in the model request.
const donor = computed(() => flux.value && !draft.init && sourceIndex.value >= 0
  ? selectedReferences.value[sourceIndex.value] : undefined)
const reference = computed(() => !source.value && !donor.value && !guide.value
  ? selectedReferences.value[backdropIndex.value] : undefined)
const backdrop = computed(() => !hideBackdrop.value && reference.value)
const hasMoves = computed(() => doc.value.elements.some(moved))
const showMask = computed(() => !flux.value && hasMoves.value && (maskOverride.value ?? !preferDetails(doc.value)))
const sourceImage = ref<HTMLImageElement>()
const montage = ref<HTMLCanvasElement>()
const ready = ref(false)
const saving = ref(false)
const picked = computed(() => doc.value.elements.filter((r) => r.crop).length)
const bounds = (r: Region) => (((adjusting.value && source.value) || donor.value) && r.crop ? r.crop : r.bbox)
const activeBox = computed({
  get: () => region.value ? bounds(region.value) : [],
  set: (box: number[]) => {
    if (donor.value) {
      region.value.crop = [...box]
      region.value.referenceId = donor.value.id
      delete region.value.reference_index
      if (drag?.handle === 'draw') region.value.bbox = [...box]
    } else if (source.value && adjusting.value) {
      const followsSource = !region.value.crop || !moved(region.value)
      region.value.crop = [...box]
      if (followsSource || drag?.handle === 'draw') region.value.bbox = box
    } else region.value.bbox = box
  },
})
function openImage() {
  const result = detected.value
  if (!result) return false
  inspector.value?.closeInspector()
  detected.value = null
  const { image, regions } = result
  const { scene, matched } = applyDetections(image, regions)
  change(() => {
    layoutSource.value = {
      imageId: image.id,
      prompt: draft.prompt.trim(),
      width: image.width,
      height: image.height,
      edit: false,
      suggested: scene.elements.length - matched,
    }
    bindLayout(scene, draft)
    doc.value = scene
    selected.value = -1
    filename.value = 'image-layout.json'
    adjusting.value = !matched
    setGuide('')
  })
  return true
}
watch(detected, openImage)
watch(
  () => source.value?.id,
  () => {
    maskOverride.value = undefined
    ready.value = false
    if (!source.value) adjusting.value = false
  }
)
function paint() {
  if (!ready.value || !montage.value || !sourceImage.value) return
  const render = showMask.value ? previewMask : composite
  render(montage.value, sourceImage.value, doc.value, !!layoutSource.value?.copy)
}
watch([doc, layoutSource, ready, showMask], paint, { deep: true, flush: 'post' })
function pixelMode(mode: string) {
  adjusting.value = mode === 'Adjust crops'
  if (!adjusting.value && layoutSource.value) {
    layoutSource.value.copy = mode === 'Copy pixels'
    if (flux.value) for (const element of doc.value.elements) delete element.copy
  }
  tool.value = 'select'
}
function detach() {
  sourceIndex.value = -1
  updatePictures([])
  createMode()
  change(() => {
    layoutSource.value = {
      prompt: draft.prompt.trim(),
      width: draft.width,
      height: draft.height,
      edit: false,
      suggested: 0,
    }
    for (const element of doc.value.elements) {
      delete element.crop
      delete element.referenceId
      delete element.reference_index
      delete element.remove
      delete element.copy
    }
  })
}
async function edit() {
  if (!source.value || saving.value) return
  saving.value = true
  try {
    await editOriginal(source.value)
    emit('apply')
  } catch (e) {
    error.value = String(e)
  } finally {
    saving.value = false
  }
}
async function exportPixels() {
  const image = sourceImage.value
  if (!image || saving.value || !ready.value) return
  saving.value = true
  try {
    const canvas = document.createElement('canvas')
    composite(canvas, image, doc.value, !!layoutSource.value?.copy)
    const blob = await new Promise<Blob>((resolve, reject) =>
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Cannot save composite.'))),
        'image/png'
      )
    )
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'layout-composite.png'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 30000)
  } catch (e) {
    error.value = String(e)
  } finally {
    saving.value = false
  }
}

function replace(raw: unknown, name: string) {
  try {
    const enhanced =
      (raw &&
        typeof raw === 'object' &&
        ('compositional_deconstruction' in raw || 'instruction_caption' in raw))
    const result = enhanced ? captionLayout(raw, doc.value.width, doc.value.height) : null
    const value = (result ? result.layout : readLayout(raw)) as Layout
    install(value, name, draft.prompt, result)
  } catch (e) {
    error.value = String(e)
  }
}
function install(value: Layout, name: string, prompt: string, result: ReturnType<typeof captionLayout> | null) {
  session.installScene(value, result ? {
    prompt, width: value.width, height: value.height, suggested: result.suggested, edit: result.edit,
  } : null)
  filename.value = name
  setGuide('')
}
function point(e: PointerEvent) {
  const { left, top, width, height } = paper.value!.getBoundingClientRect()
  const step = snap.value ? 25 : 1
  return [
    Math.round(((e.clientX - left) * 1000) / width / step) * step,
    Math.round(((e.clientY - top) * 1000) / height / step) * step,
  ]
}
// Match Diffusion Desk: rank all visible hits by area, then document
// order. Use the actual pointer position even when grid snapping is on.
type PickPoint = { x: number; y: number; hits: Region[] }
let lastPick: PickPoint | undefined
function hitTest(e: PointerEvent): PickPoint {
  const rect = paper.value!.getBoundingClientRect()
  const x = e.clientX - rect.left, y = e.clientY - rect.top
  const px = x * 1000 / rect.width, py = y * 1000 / rect.height
  const hits = doc.value.elements.filter((r, i) => {
    if (!visible(r, i)) return false
    const [top, left, bottom, right] = bounds(r)
    return left <= px && px <= right && top <= py && py <= bottom
  })
  const area = (r: Region) => {
    const [top, left, bottom, right] = bounds(r)
    return (right - left) * (bottom - top)
  }
  hits.sort((a, b) => area(a) - area(b))
  return {x, y, hits}
}
function visible(r: Region, i: number) {
  return !donor.value || (r.crop && sourceNumber(r, draft) === sourceIndex.value) || i === selected.value
}
function clickBox(pick: PickPoint) {
  const {x, y, hits} = pick
  const prev = lastPick
  const repeat = prev && Math.hypot(x - prev.x, y - prev.y) <= 8 &&
    hits.length === prev.hits.length && hits.every((r, i) => r === prev.hits[i])
  const next = repeat ? (hits.indexOf(region.value) + 1) % hits.length : 0
  select(doc.value.elements.indexOf(hits[next]), pick)
}
let drag: null | {
  pick?: PickPoint
  x: number
  y: number
  handle: string
  original: number[]
  before: string
  pointer: number
  clientX: number
  clientY: number
  moved: boolean
} = null
function down(e: PointerEvent) {
  if (e.button !== 0 || drag) return
  finish()
  const before = past(),
    [x, y] = point(e)
  const target = e.target as HTMLElement
  let pick: PickPoint | undefined
  let handle = target.dataset.handle || 'move'
  if (tool.value !== 'select') {
    handle = 'draw'
    selected.value =
      doc.value.elements.push({
        type: tool.value,
        text: '',
        desc: '',
        color_palette: [],
        bbox: drawBox(x, y, x, y),
      }) - 1
  } else if (handle !== 'move') {
    // Tiny boxes can be entirely covered by their handles. A tap still
    // selects, while moving the pointer always resizes via that handle.
    const point = hitTest(e)
    if (point.hits.length) pick = point
  } else {
    pick = hitTest(e)
    if (!pick.hits.length) {
      selected.value = -1
      lastPick = undefined
      return
    }
    // A drag keeps the selected layer. Only cycle on a completed click.
    if (!pick.hits.includes(region.value)) selected.value = doc.value.elements.indexOf(pick.hits[0])
  }
  if (!pick) lastPick = undefined
  drag = { x, y, pick, handle, original: activeBox.value, before, pointer: e.pointerId, clientX: e.clientX, clientY: e.clientY, moved: false }
  paper.value!.setPointerCapture(e.pointerId)
}
function move(e: PointerEvent) {
  if (!drag || drag.pointer !== e.pointerId) return
  const [x, y] = point(e)
  const d = drag
  if (!d.moved && Math.hypot(e.clientX - d.clientX, e.clientY - d.clientY) < 4) return
  lastPick = undefined
  d.moved = true
  activeBox.value =
    d.handle === 'draw'
      ? drawBox(d.x, d.y, x, y)
      : transform(d.original, x - d.x, y - d.y, d.handle)
}
function end(e?: PointerEvent, cancel = false) {
  if (!drag || (e && drag.pointer !== e.pointerId)) return
  const d = drag
  drag = null
  if (paper.value?.hasPointerCapture(d.pointer)) paper.value.releasePointerCapture(d.pointer)
  const [y, x, b, r] = activeBox.value
  if (cancel || (d.handle === 'draw' && (b - y < 5 || r - x < 5))) {
    const [value, i] = JSON.parse(d.before)
    doc.value = value
    selected.value = i
  } else {
    if (d.handle === 'draw' && source.value && (!flux.value || adjusting.value)) region.value.crop = [...region.value.bbox]
    if (d.pick && !d.moved) clickBox(d.pick)
    else remember(d.before)
    if (d.handle === 'draw') select(selected.value)
    if (d.handle === 'draw' && region.value.type === 'text')
      nextTick(() => inspector.value?.focusText())
  }
  tool.value = 'select'
}
function key(e: KeyboardEvent) {
  if (!paper.value?.getClientRects().length || document.querySelector('dialog[open]') ||
      (e.target as HTMLElement).closest('input,textarea,select,[contenteditable],.desk-controls form')) return
  if (e.key === 'Escape') {
    end(undefined, true)
    tool.value = 'select'
    return
  }
  if (drag) return
  const k = e.key.toLowerCase(),
    step = e.shiftKey ? 10 : 1
  if ((e.ctrlKey || e.metaKey) && k === 'z')
    moveLayout(e.shiftKey)
  else if ((e.ctrlKey || e.metaKey) && k === 'd') duplicate()
  else if (k === 'delete' || k === 'backspace') remove()
  else if (region.value && k.startsWith('arrow'))
    change(
      () =>
        (activeBox.value = transform(
          activeBox.value,
          k === 'arrowleft' ? -step : k === 'arrowright' ? step : 0,
          k === 'arrowup' ? -step : k === 'arrowdown' ? step : 0
        ))
    )
  else return
  e.preventDefault()
}
function style(box: number[]) {
  const [y, x, b, r] = box
  return {
    top: y / 10 + '%',
    left: x / 10 + '%',
    width: (r - x) / 10 + '%',
    height: (b - y) / 10 + '%',
  }
}
function fit() {
  paper.value?.querySelectorAll<HTMLElement>('.letters').forEach((label) => {
    const box = label.parentElement!
    label.style.fontSize = '100px'
    label.style.fontSize =
      100 *
        Math.min(
          box.clientWidth / Math.max(1, label.offsetWidth),
          box.clientHeight / Math.max(1, label.offsetHeight)
        ) +
      'px'
  })
}
const observer = new ResizeObserver(fit)
onMounted(() => {
  openImage()
  observer.observe(paper.value!)
  window.addEventListener('keydown', key)
})
onUnmounted(() => {
  observer.disconnect()
  window.removeEventListener('keydown', key)
})
watch([doc, guide, backdrop], fit, { deep: true, flush: 'post' })
async function load(e: Event, isGuide = false) {
  const el = e.target as HTMLInputElement,
    f = el.files?.[0]
  el.value = ''
  if (!f) return
  if (isGuide) {
    setGuide(URL.createObjectURL(f))
    return
  }
  try {
    if (f.size > 1024 * 1024) throw new Error('Choose a JSON file smaller than 1 MiB.')
    replace(JSON.parse(await f.text()), f.name)
  } catch (e) {
    error.value = String(e)
  }
}
function save() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([json.value], { type: 'application/json' }))
  a.download = file.value + '.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 30000)
}
function clearInputs() {
  try {
    useLayout()
    updatePictures([])
    createMode()
    emit('apply')
  } catch (e) {
    error.value = String(e)
  }
}
const inspector = ref<InstanceType<typeof ObjectInspector>>()
async function select(index: number, pick?: PickPoint) {
  lastPick = pick
  inspector.value?.closeInspector()
  finish()
  selected.value = index
  tool.value = 'select'
  emit('reveal')
  if (donor.value && region.value?.crop) sourceIndex.value = sourceNumber(region.value, draft)
  await nextTick()
  if (!region.value || !inspector.value) return
  inspector.value.open()
}
function draw(type: 'obj' | 'text') {
  tool.value = type
  emit('reveal')
  nextTick(() => paper.value?.scrollIntoView({block:'nearest'}))
}
function importCaption(text: string, result: ReturnType<typeof captionLayout>) {
  install(result.layout as Layout, 'layout.json', text, result)
  emit('reveal')
}
defineExpose({json, importCaption, draw})
</script>
<template>
  <div class="editor integrated" @focusin="session.beginField" @focusout="finish">
    <Teleport defer to="#canvas-tools">
    <div class="ed-toolbar">
      <div class="ed-tools island">
        <button
          v-for="[id, label] in tools"
          :key="id"
          :aria-label="label"
          :title="label"
          :aria-pressed="tool === id"
          @click="tool = id"
        >
          <b>{{ id === 'text' ? 'T' : id === 'obj' ? '□' : '↖' }}</b> {{ label }}
        </button>
      </div>
      <button
        class="desk-icon-button"
        title="Undo"
        :disabled="!undo.length"
        @click="moveLayout(false)"
      >
        <Icon name="undo" />
      </button>
      <button
        class="desk-icon-button"
        title="Redo"
        :disabled="!redo.length"
        @click="moveLayout(true)"
      >
        <Icon name="redo" />
      </button>
      <ActionMenu label="Layout">
        <template v-if="reference">
          <button :aria-pressed="!hideBackdrop" @click="hideBackdrop = !hideBackdrop">Show reference</button>
          <select v-if="draft.referenceIds.length > 1" v-model.number="backdropIndex"
            class="backdrop-select" aria-label="Preview reference" @change="hideBackdrop = false">
            <option v-for="(r, i) in selectedReferences" :key="draft.referenceIds[i]" :disabled="!r" :value="i">Reference {{ i + 1 }}</option>
          </select>
          <button v-if="options.grounding && doc.elements.length"
            @click="hideBackdrop = false; matchReference(reference)">Match boxes to reference</button>
        </template>
        <button :aria-pressed="grid" @click="grid = !grid">Grid</button>
        <button :aria-pressed="snap" title="Snap to a 25-unit grid" @click="snap = !snap">
          Snap
        </button>
        <button v-if="!layoutSource?.imageId && !donor" @click="guideInput?.click()">Overlay</button>
        <button v-if="layoutSource?.imageId" class="desk-text-button" @click="detach">
          Layout only</button>
        <button v-else-if="current" class="desk-text-button" @click="trace">Trace result</button>
        <button
          v-if="current?.hasLayout && options.grounding && layoutSource?.imageId !== current.id"
          class="desk-text-button"
          title="Detect regions in the rendered image instead of using the saved boxes"
          @click="locate(current)"
        >
          Detect regions
        </button>
      <button
        class="desk-text-button"
        @click="replace({ width: doc.width, height: doc.height }, 'layout.json')"
      >
        New
      </button>
      <input type="file" hidden ref="importInput" accept=".json" @change="load($event)" />
      <input
        type="file"
        hidden
        ref="guideInput"
        accept="image/png,image/jpeg,image/webp"
        @change="load($event, true)"
      />
      <button class="btn btn-secondary" @click="importInput?.click()">Import JSON</button>
      <button class="btn btn-secondary" @click="save">Export JSON</button>
      <template v-if="layoutSource?.imageId">
        <button class="btn btn-secondary" :disabled="!ready || saving" @click="exportPixels()">
          Save PNG
        </button>
        <button
          class="btn btn-secondary"
          :disabled="!ready || saving || !!relating"
          @click="edit"
          :title="flux ? 'Use original references with FLUX source and target boxes' : 'Use the original and automatically mask moved regions'"
        >
          Edit from original
        </button>
      </template>
      <button v-if="draft.referenceIds.length" class="btn btn-secondary" :disabled="saving || !!relating"
        @click="clearInputs" title="Use the layout without input pictures">Clear inputs</button>
      </ActionMenu>
    </div>
    </Teleport>
    <Teleport defer to="#composition-controls">
    <SceneControls :has-source="!!source" @draw="draw" @select="select" />
    </Teleport>
    <section class="ed-stage">
        <select v-if="flux && !draft.init && draft.referenceIds.length && (!source || layoutSource?.referenceId)"
          class="form-select" aria-label="Layout view" v-model.number="sourceIndex">
          <option :value="-1">Target layout</option>
          <option v-for="(_, i) in selectedReferences" :key="i" :value="i">Source {{ i + 1 }}</option>
        </select>
      <div v-if="source && layoutSource && !donor" class="ed-tools island pixel-tools">
        <button
          v-for="name in ['Adjust crops', 'Move pixels', 'Copy pixels']"
          :key="name"
          :aria-pressed="
            adjusting
              ? name === 'Adjust crops'
              : name === (layoutSource.copy ? 'Copy pixels' : 'Move pixels')
          "
          @click="pixelMode(name)"
        >
          {{ name }}
        </button>
        <button
          v-if="!flux && hasMoves && !adjusting"
          :aria-pressed="showMask"
          @click="maskOverride = !showMask"
        >
          Mask preview
        </button>
      </div>
      <div class="ed-info" v-if="donor || source || layoutSource?.suggested">
        <span v-if="donor">Draw the source box, then switch to Target layout to position it.</span>
        <span v-else-if="source"
          >{{ picked }} / {{ doc.elements.length }} crops ·
          {{
            adjusting ? 'Adjust or draw boxes on the original' : 'Drag a box to rearrange pixels'
          }}</span
        >
        <span v-else>Suggested positions · drag to adjust</span>
      </div>
      <span v-if="tool !== 'select'" class="drawing-tip">Drag to draw a region</span>
      <div v-if="layoutSource?.imageId" class="ed-info">
        <span>{{
          !source
            ? 'Source unavailable in Gallery.'
            : showMask && !adjusting
              ? 'Teal shows the edit area on the original.'
              : 'Cutout preview only. Edits start from the original.'
        }}</span
        >
      </div>
      <div v-if="guide" class="ed-tools island">
        <label
          >Opacity <input type="range" min="0" max="100" v-model.number="guideOpacity"
        /></label>
        <button @click="setGuide('')">Clear overlay</button>
      </div>
      <div class="ed-frame">
        <div
          ref="paper"
          class="paper"
          :class="{ grid, drawing: tool !== 'select' }"
          :style="{
            '--ratio': doc.width / doc.height,
            '--stock': doc.color_palette[0] || '#f8f6ef',
            '--sun': doc.color_palette[2] || '#DB2717',
          }"
          @pointerdown.prevent="down"
          @pointermove="move"
          @pointerup="end($event)"
          @pointercancel="end($event, true)"
          @lostpointercapture="end($event, true)"
        >
          <img v-if="donor" :src="referenceMedia(donor)" alt="Source picture" />
          <template v-if="source">
            <img
              ref="sourceImage"
              :key="source.id"
              v-show="!donor && (adjusting || !ready)"
              :src="'name' in source ? referenceMedia(source) : media(source)"
              alt="Original image"
              @load="ready = true"
              @error="error = 'Cannot load the source image.'"
            />
            <canvas
              ref="montage"
              v-show="ready && !adjusting && !donor"
              class="montage"
              aria-label="Composite preview"
            />
          </template>
          <img v-else-if="backdrop" class="layout-reference" :src="referenceMedia(backdrop)"
            alt="Layout reference" draggable="false" />
          <img v-else-if="!reference && current?.hasLayout && !guide && !donor" :src="media(current)" alt="Rendered image" />
          <img v-else-if="guide && !donor" :src="guide" alt="" :style="{ opacity: guideOpacity / 100 }" />
          <div
            v-for="(r, i) in doc.elements"
            :key="i"
            :data-region="i"
            v-show="visible(r, i)"
            class="box"
            :class="{
              chosen: i === selected,
              located: source && r.crop,
              unmatched: source && !r.crop,
            }"
            :style="style(bounds(r))"
          >
            <div
              class="box-content"
              :style="{ color: r.color_palette[0] || doc.color_palette[1] || '#151515' }"
            >
              <template v-if="!guide && !source && !donor && !backdrop && (reference || !current?.hasLayout)">
                <span v-if="r.type === 'text'" class="letters">{{ r.text || 'Text' }}</span>
                <Train v-else-if="r.desc === poster.elements[2].desc" />
                <div
                  v-else
                  class="object"
                  :title="r.desc"
                  :style="{ background: (r.color_palette[0] || '#14b8a6') + '30' }"
                >
                  <span>{{ r.desc || 'Object ' + (i + 1) }}</span>
                </div>
              </template>
            </div>
            <template v-if="i === selected && tool === 'select'">
              <i
                v-for="h in handles"
                :key="h"
                :data-handle="h"
                :style="{
                  top: h.includes('n') ? '0' : h.includes('s') ? '100%' : '50%',
                  left: h.includes('w') ? '0' : h.includes('e') ? '100%' : '50%',
                  cursor: h + '-resize',
                }"
              />
            </template>
          </div>
        </div>
      </div>
    </section>
    <ObjectInspector ref="inspector" :paper="paper" :source="!!source" :donor="!!donor"
      :source-index="sourceIndex" v-model:box="activeBox" @select="select" />
  </div>
</template>

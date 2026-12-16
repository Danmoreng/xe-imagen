<script setup lang="ts">
import { computed, ref, onMounted, onUnmounted, watch, nextTick } from 'vue'
import {
  layout as doc,
  draft,
  flux,
  activeModel,
  options,
  relate,
  relating,
  relationJob,
  cancelJob,
  cancelling,
  linkTransaction,
  gpuBlocked,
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
import { updatePictures } from './pictureLabels'
import { readLayout, encodeLayout, roundGrid } from './schema.js'

import { applyDetections, composite } from './cutouts'
import { moved, preferDetails, previewMask } from './layoutEdit'
import { canLink, detachRegion, duplicateRegion, reorderRegions, unlink } from './relationships'
import { captionLayout } from './composition.js'
import { transform, pixels, drawBox } from './geometry.js'
import poster from '../../../tools/imagegen/poster.json'
import ActionMenu from './ActionMenu.vue'
import Icon from '../components/AppIcon.vue'
import Train from './Train.vue'
import Palette from './Palette.vue'

const emit = defineEmits<{ apply: []; reveal: [] }>()
const selected = ref(doc.value.elements.length ? 0 : -1),
  region = computed(() => doc.value.elements[selected.value])
const tool = ref<'select' | 'text' | 'obj'>('select'),
  grid = ref(false),
  snap = ref(false)
const guideOpacity = ref(70)
const paper = ref<HTMLElement>(),
  importInput = ref<HTMLInputElement>(),
  guideInput = ref<HTMLInputElement>()
const lettering = ref<HTMLTextAreaElement>()
const filename = ref('layout.json')
const file = computed(
  () =>
    filename.value
      .replace(/\.json$/i, '')
      .replace(/[^a-zA-Z0-9_-]/g, '_')
      .replace(/^-+/, '')
      .slice(0, 84) || 'layout'
)
const json = computed(() => encodeLayout(doc.value, flux.value, !!layoutSource.value?.copy))
const trace = () => current.value && setGuide(media(current.value))
const tools = [
  ['select', 'Select'],
  ['text', 'Text'],
  ['obj', 'Object'],
] as const
const handles = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']
const undo = ref<string[]>([]),
  redo = ref<string[]>([])
const source = computed(() => {
  const saved = layoutSource.value?.referenceId
  const ref = selectedReferences.value[0]
  if (saved && ref?.id === saved) return ref
  return images.value.find((i) => i.id === layoutSource.value?.imageId)
})
// Source coordinates are independent of the target canvas. Choosing a
// reference here never reorders the images in the model request.
const sourceIndex = ref(-1)
const donor = computed(() => flux.value && !draft.init && sourceIndex.value >= 0
  ? selectedReferences.value[sourceIndex.value] : undefined)
const adjusting = ref(false)
const maskOverride = ref<boolean>()
const hasMoves = computed(() => doc.value.elements.some(moved))
const showMask = computed(() => !flux.value && hasMoves.value && (maskOverride.value ?? !preferDetails(doc.value)))
const sourceImage = ref<HTMLImageElement>()
const montage = ref<HTMLCanvasElement>()
const ready = ref(false)
const saving = ref(false)
const picked = computed(() => doc.value.elements.filter((r) => r.crop).length)
const bounds = (r: Region) => (((adjusting.value && source.value) || donor.value) && r.crop ? r.crop : r.bbox)
const activeBox = computed({
  get: () => bounds(region.value),
  set: (box: number[]) => {
    if (donor.value) {
      region.value.crop = [...box]
      region.value.reference_index = sourceIndex.value
      if (drag?.handle === 'draw') region.value.bbox = [...box]
    } else {
      region.value.bbox = box
      if (source.value && adjusting.value) region.value.crop = [...box]
    }
  },
})
function openImage() {
  const result = detected.value
  if (!result) return false
  closeInspector()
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

const px = computed(() =>
  region.value ? pixels(activeBox.value, doc.value.width, doc.value.height) : []
)
const past = () => JSON.stringify([doc.value, selected.value, layoutSource.value])
let checkpoint = '',
  typing: EventTarget | null = null
function remember(before: string) {
  if (before && before !== past()) {
    undo.value.push(before)
    if (undo.value.length > 80) undo.value.shift()
    redo.value = []
  }
}
function begin(e: Event) {
  if ((e.target as HTMLElement).matches('input,textarea,select') && typing !== e.target) {
    typing = e.target
    checkpoint = past()
  }
}
function finish() {
  if (typing) {
    remember(checkpoint)
    typing = null
  }
}
function change(action: () => void) {
  finish()
  const before = past()
  action()
  remember(before)
}
function restore(from: string[], to: string[]) {
  finish()
  if (!from.length) return
  to.push(past())
  const [value, index, source] = JSON.parse(from.pop()!)
  layoutSource.value = source
  doc.value = value
  selected.value = index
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
    change(() => {
      layoutSource.value = result
        ? {
            prompt,
            width: value.width,
            height: value.height,
            suggested: result.suggested,
            edit: result.edit,
          }
        : null
      doc.value = value
      selected.value = value.elements.length ? 0 : -1
      filename.value = name
      setGuide('')
    })
}
function setPixel(i: number, e: Event) {
  const el = e.target as HTMLInputElement
  if (Number.isFinite(el.valueAsNumber)) {
    const v = roundGrid((1000 * el.valueAsNumber) / (i % 2 ? doc.value.height : doc.value.width))
    const [y, x, b, r] = activeBox.value
    change(() => {
      activeBox.value = [
        transform([y, x, b, r], v - x, 0),
        transform([y, x, b, r], 0, v - y),
        transform([y, x, b, r], x + v - r, 0, 'e'),
        transform([y, x, b, r], 0, y + v - b, 's'),
      ][i]
    })
  }
  el.value = String(px.value[i])
}
const linkedTo = ref(-1)
const incoming = computed(() =>
  doc.value.elements.map((r, i) => ({ r, i })).filter(({ r }) => r.link?.target === selected.value)
)
const targets = computed(() =>
  doc.value.elements
    .map((r, i) => ({ r, i }))
    .filter(({ i }) => canLink(doc.value, selected.value, i))
)
const labelFor = (r: Region, i: number) =>
  String(i + 1).padStart(2, '0') + ' · ' + (r.desc.split('\n')[0].trim().slice(0, 55) || 'Object')
function resetTarget() {
  linkedTo.value = region.value?.link?.target ?? -1
}
watch(
  [region, () => region.value?.link, () => region.value?.link?.target, () => region.value?.type],
  resetTarget,
  {
    immediate: true,
  }
)
function chooseTarget(e: Event) {
  const index = Number((e.target as HTMLSelectElement).value)
  if (index < 0 && region.value.link) change(() => unlink(doc.value, selected.value))
  linkedTo.value = index
  if (index >= 0 && region.value.link)
    void relate(selected.value, index, region.value.link.relationship)
}
function chooseRelationship(e: Event) {
  const el = e.target as HTMLSelectElement
  const value = el.value
  el.value = region.value.link?.relationship || ''
  if (value) void relate(selected.value, linkedTo.value, value)
}
onMounted(() => {
  linkTransaction.value = (action) => {
    if (drag) error.value = 'Finish moving the region and select the relationship again.'
    else change(action)
  }
})
onUnmounted(() => {
  linkTransaction.value = null
})
watch(relating, (task, previous) => {
  if (!task && previous && region.value?.link) resetTarget()
})
function changeType(e: Event) {
  const type = (e.target as HTMLSelectElement).value as Region['type']
  change(() => {
    if (type === 'text') detachRegion(doc.value, selected.value)
    region.value.type = type
  })
}
function reorder(delta: number) {
  const i = selected.value
  if (!doc.value.elements[i + delta]) return
  change(() => {
    reorderRegions(doc.value, () =>
      doc.value.elements.splice(i + delta, 0, doc.value.elements.splice(i, 1)[0])
    )
    selected.value += delta
  })
}
function duplicate() {
  if (!region.value) return
  change(() => {
    const copy = duplicateRegion(doc.value, selected.value)
    copy.bbox = transform(copy.bbox, 24, 24)
    reorderRegions(doc.value, () => doc.value.elements.splice(++selected.value, 0, copy))
  })
}
function remove() {
  if (region.value)
    change(() => {
      detachRegion(doc.value, selected.value)
      reorderRegions(doc.value, () => doc.value.elements.splice(selected.value, 1))
      selected.value = Math.min(selected.value, doc.value.elements.length - 1)
    })
}
function point(e: PointerEvent) {
  const { left, top, width, height } = paper.value!.getBoundingClientRect()
  const step = snap.value ? 25 : 1
  return [
    Math.round(((e.clientX - left) * 1000) / width / step) * step,
    Math.round(((e.clientY - top) * 1000) / height / step) * step,
  ]
}
let drag: null | {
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
  const hit = target.closest<HTMLElement>('[data-region]')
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
  } else {
    selected.value = hit ? Number(hit.dataset.region) : -1
    if (!hit) return
  }
  drag = { x, y, handle, original: activeBox.value, before, pointer: e.pointerId, clientX: e.clientX, clientY: e.clientY, moved: false }
  paper.value!.setPointerCapture(e.pointerId)
}
function move(e: PointerEvent) {
  if (!drag || drag.pointer !== e.pointerId) return
  const [x, y] = point(e)
  const d = drag
  if (!d.moved && Math.hypot(e.clientX - d.clientX, e.clientY - d.clientY) < 4) return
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
    if (d.handle === 'move' && !d.moved) select(selected.value)
    else remember(d.before)
    if (d.handle === 'draw') select(selected.value)
    if (d.handle === 'draw' && region.value.type === 'text')
      nextTick(() => lettering.value?.focus())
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
    e.shiftKey ? restore(redo.value, undo.value) : restore(undo.value, redo.value)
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
watch([doc, guide], fit, { deep: true, flush: 'post' })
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
const inspector = ref<HTMLDialogElement>()
const inspecting = ref(false)
let baseline = ''
let initialUndo: string[] = []
let initialRedo: string[] = []
function positionInspector() {
  const panel = inspector.value
  const anchor = paper.value?.querySelector('.box.chosen')
  if (!panel?.open || !anchor) return
  const r = anchor.getBoundingClientRect()
  const w = panel.offsetWidth, h = panel.offsetHeight
  const right = window.innerWidth - r.right
  const below = window.innerHeight - r.bottom
  const horizontal = Math.max(right, r.left) >= w + 22
  const x = horizontal ? (right > r.left ? r.right + 14 : r.left - w - 14) : (r.left + r.right - w) / 2
  const y = horizontal ? (r.top + r.bottom - h) / 2 : (below > r.top ? r.bottom + 14 : r.top - h - 14)
  const fit = (value: number, max: number) => Math.max(8, Math.min(value, max - 8)) + 'px'
  if (window.innerWidth < 850) {
    // Keep a strip of canvas visible above the inspector even on a phone.
    panel.style.maxHeight = '62dvh'
    panel.style.top = 'auto'
    panel.style.bottom = '8px'
    panel.style.left = fit((window.innerWidth - w) / 2, window.innerWidth - w)
    return
  }
  panel.style.maxHeight = ''
  panel.style.bottom = ''
  panel.style.left = fit(x, window.innerWidth - w)
  panel.style.top = fit(y, window.innerHeight - h)
}
const resizePanel = new ResizeObserver(positionInspector)
onMounted(() => {
  resizePanel.observe(inspector.value!)
  window.addEventListener('resize', positionInspector)
})
onUnmounted(() => {
  resizePanel.disconnect()
  window.removeEventListener('resize', positionInspector)
})
watch([selected, doc], positionInspector, { deep: true, flush: 'post' })
function closeInspector(cancel = false) {
  finish()
  inspecting.value = false
  inspector.value?.close()
  if (cancel && baseline) {
    const [value, index, source] = JSON.parse(baseline)
    doc.value = value
    selected.value = index
    layoutSource.value = source
    undo.value = initialUndo
    redo.value = initialRedo
  }
  baseline = ''
}
async function select(index: number) {
  finish()
  selected.value = index
  tool.value = 'select'
  emit('reveal')
  if (donor.value && region.value?.crop) sourceIndex.value = region.value.reference_index ?? 0
  await nextTick()
  if (!region.value || !inspector.value) return
  const box = paper.value?.querySelector('.chosen')
  box?.scrollIntoView({block: window.innerWidth < 850 ? 'center' : 'nearest'})
  if (!inspector.value.open) {
    baseline = past()
    initialUndo = [...undo.value]
    initialRedo = [...redo.value]
    inspecting.value = true
    inspector.value.showModal()
    inspector.value.scrollTop = 0
    if (window.innerWidth < 850 && box) {
      window.scrollBy(0, box.getBoundingClientRect().top - 76)
    }
  }
  positionInspector()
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
  <div class="editor integrated" @focusin="begin" @focusout="finish">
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
        @click="restore(undo, redo)"
      >
        <Icon name="undo" />
      </button>
      <button
        class="desk-icon-button"
        title="Redo"
        :disabled="!redo.length"
        @click="restore(redo, undo)"
      >
        <Icon name="redo" />
      </button>
      <ActionMenu label="Layout">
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
    <div class="editor scene-controls" @focusin="begin" @focusout="finish">
    <details class="ed-left">
      <summary>Scene &amp; style</summary>
      <section>
        <h3>Scene</h3>
        <p v-if="layoutSource?.edit" class="caption-note">
          Edit instructions converted to a scene.
        </p>
        <small v-if="flux">Link a description to a region with &lt;obj_1&gt;, &lt;obj_2&gt; and so on.</small>
        <label>Background<textarea rows="3" class="form-control" v-model="doc.background" /></label>
      </section>
      <section>
        <h3>Style</h3>
        <select v-model="doc.style" aria-label="Style" class="form-select">
          <option value="none">None</option>
          <option value="art_style">Art &amp; design</option>
          <option value="photo">Photography</option>
        </select>
        <template v-if="doc.style !== 'none'">
          <label
            >{{ doc.style === 'photo' ? 'Photographic style' : 'Art direction'
            }}<input class="form-control" v-model="doc[doc.style]"
          /></label>
          <div>
            Global palette<Palette @change="change" :colors="doc.color_palette" :limit="16" />
          </div>
          <label>Medium<input class="form-control" v-model="doc.medium" /></label>
          <label>Lighting<input class="form-control" v-model="doc.lighting" /></label>
          <label>Aesthetics<input class="form-control" v-model="doc.aesthetics" /></label>
        </template>
        <label
          >Prompt indentation<input
            class="form-control"
            type="number"
            min="0"
            max="8"
            :value="doc.indent"
            @change="
              doc.indent = Math.max(
                0,
                Math.min(8, Math.round(Number(($event.target as HTMLInputElement).value)))
              )
            "
        /></label>
      </section>
    </details>
    <aside class="ed-right island">
      <section>
        <div class="scene-start">
          <h3>Objects · {{ doc.elements.length }}</h3>
          <button class="desk-text-button" @click="draw('obj')">+ Object</button>
          <button class="desk-text-button" @click="draw('text')">+ Text</button>
        </div>
        <div class="layers">
          <button
            v-for="(r, i) in doc.elements"
            :key="i"
            :aria-pressed="i === selected"
            @click="select(i)"
          >
            <small>{{ String(i + 1).padStart(2, '0') }}</small
            ><b v-if="source && !r.crop" title="No pixel match">?</b
            ><b v-else>{{ r.type === 'text' ? 'T' : '□' }}</b>
            <span>{{ r.type === 'text' ? r.text || 'Text' : r.desc || 'Object' }}</span
            ><small v-if="r.link" class="link-badge" :title="r.link.relationship"
              >↗ {{ r.link.target + 1 }}</small
            ><i :style="{ background: r.color_palette[0] }"></i>
          </button>
        </div>
        <div class="desk-toolbar-actions">
          <button
            class="desk-icon-button"
            title="Move earlier"
            :disabled="selected <= 0"
            @click="reorder(-1)"
          >
            ↑
          </button>
          <button
            class="desk-icon-button"
            title="Move later"
            :disabled="!region || selected >= doc.elements.length - 1"
            @click="reorder(1)"
          >
            ↓
          </button>
          <button
            class="desk-icon-button ms-auto"
            title="Duplicate region"
            :disabled="!region"
            @click="duplicate"
          >
            <Icon name="copy" />
          </button>
          <button
            class="desk-icon-button"
            title="Delete region"
            :disabled="!region"
            @click="remove"
          >
            <Icon name="trash" />
          </button>
        </div>
      </section>
    </aside>
    </div>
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
          <img v-else-if="current?.hasLayout && !guide && !donor" :src="media(current)" alt="Rendered image" />
          <img v-else-if="guide && !donor" :src="guide" alt="" :style="{ opacity: guideOpacity / 100 }" />
          <div
            v-for="(r, i) in doc.elements"
            :key="i"
            :data-region="i"
            v-show="!donor || (r.crop && (r.reference_index ?? 0) === sourceIndex) || i === selected"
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
              <template v-if="!guide && !source && !donor && !current?.hasLayout">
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
    <dialog class="region-pop" ref="inspector" aria-label="Object settings" @cancel.prevent="closeInspector(true)">
      <div class="pop-actions">
        <strong>{{ region?.type === 'text' ? 'Text' : 'Object' }} {{ selected + 1 }}</strong>
        <button class="desk-text-button" @click="closeInspector(true)">Cancel</button>
        <button class="btn btn-primary" @click="closeInspector()">Done</button>
      </div>
      <div v-if="relating && inspecting" class="pop-actions" role="status">
        Linking objects…
        <button v-if="relationJob" class="desk-text-button" :disabled="!!cancelling" @click="cancelJob(relationJob)">Stop</button>
      </div>
      <aside class="ed-right">
      <template v-if="region">
        <section>
          <small v-if="source">{{
            region.crop
              ? 'Source · ' + region.crop.join(', ')
              : flux ? 'New region · use Adjust crops to mark an existing source.' : 'No match · use Adjust crops to define this region.'
          }}</small>
          <small v-if="flux && donor">Editing source coordinates for Picture {{ sourceIndex + 1 }}</small>
          <template v-if="flux && region.crop && (source || draft.referenceIds.length)">
            <label><input type="checkbox" v-model="region.remove" /> Remove from image on edit</label>
            <label v-if="!region.remove && !source"><input type="checkbox" v-model="region.copy" /> Keep original and copy</label>
            <label v-if="draft.referenceIds.length > 1">Source picture
              <select class="form-select" :value="region.reference_index ?? 0"
                @change="region.reference_index = Number(($event.target as HTMLSelectElement).value)">
                <option v-for="(_, i) in draft.referenceIds" :key="i" :value="i">Picture {{ i + 1 }}</option>
              </select>
            </label>
          </template>
          <label
            >Type<select class="form-select" :value="region.type" @change="changeType">
              <option value="text">Text</option>
              <option value="obj">Object</option>
            </select></label
          >
          <label v-if="region.type === 'text'"
            >Exact text<textarea
              class="form-control"
              ref="lettering"
              v-model="region.text"
              rows="2"
            />
          </label>
          <label>Description<textarea class="form-control" v-model="region.desc" rows="3" /></label>
          <button
            v-for="{ r, i } in incoming"
            :key="i"
            class="desk-text-button link-incoming"
            @click="select(i)"
            :title="r.link?.relationship"
          >
            ↖ {{ labelFor(r, i) }}
          </button>
          <div
            v-if="
              region.type === 'obj' &&
              options.relationships?.length &&
              (targets.length || region.link)
            "
            class="object-link"
          >
            <label
              >Attached to<select
                class="form-select"
                :value="linkedTo"
                aria-label="Attached to"
                @change="chooseTarget"
                :disabled="!!relating || (gpuBlocked && !!region.link)"
              >
                <option :value="-1">None</option>
                <option v-for="{ r, i } in targets" :key="i" :value="i">
                  {{ labelFor(r, i) }}
                </option>
              </select></label
            >
            <template v-if="linkedTo >= 0">
              <label
                >Relationship<select
                  class="form-select"
                  aria-label="Relationship"
                  :value="region.link?.relationship || ''"
                  :disabled="!!relating || gpuBlocked"
                  @change="chooseRelationship"
                >
                  <option disabled value="">Choose a relationship</option>
                  <option v-for="name in options.relationships" :key="name" :value="name">
                    {{ name }}
                  </option>
                </select></label
              >
              <small v-if="gpuBlocked">Wake the GPU to link objects.</small>
              <template v-if="region.link">
                <small class="link-summary">{{ region.link.additions.scene }}</small>
                <div class="link-actions">
                  <button
                    class="desk-text-button"
                    :disabled="!!relating || gpuBlocked"
                    @click="relate(selected, linkedTo, region.link.relationship)"
                  >
                    Refresh with Qwen
                  </button>
                  <button
                    class="desk-text-button"
                    :disabled="!!relating"
                    @click="change(() => unlink(doc, selected))"
                  >
                    Unlink
                  </button>
                </div>
              </template>
              <small v-else-if="!gpuBlocked"
                >Qwen3-VL will update the scene and both descriptions. Boxes stay in place.</small
              >
            </template>
          </div>
          <div>
            Region palette<Palette @change="change" :colors="region.color_palette" :limit="5" />
          </div>
        </section>
        <section>
          <h3>Position &amp; size <small>Pixels</small></h3>
          <div class="ed-xy">
            <label v-for="(label, i) in ['X', 'Y', 'Width', 'Height']" :key="label"
              >{{ label
              }}<input
                type="number"
                class="form-control"
                :value="px[i]"
                @change="setPixel(i, $event)"
            /></label>
          </div>
          <small>Bounding box · {{ bounds(region).join(', ') }}</small>
        </section>
      </template>
      <div class="pop-actions">
        <button class="desk-text-button" @click="duplicate">Duplicate</button>
        <button class="desk-text-button" @click="closeInspector(); remove()">Delete</button>
      </div>
      </aside>
    </dialog>
  </div>
</template>

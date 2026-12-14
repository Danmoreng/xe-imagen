<script setup lang="ts">
import { computed, ref, onMounted, onUnmounted, watch, nextTick } from 'vue'
import {
  layout as doc,
  draft,
  flux,
  options,
  relate,
  relating,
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
import { readLayout, encodeLayout, sizeCheck, roundGrid } from './schema.js'
import Resolution from './Resolution.vue'
import { applyDetections, composite } from './cutouts'
import { moved, preferDetails, previewMask } from './layoutEdit'
import { canLink, detachRegion, duplicateRegion, reorderRegions, unlink } from './relationships'
import { captionLayout } from './composition.js'
import { transform, pixels, drawBox } from './geometry.js'
import poster from '../../../tools/imagegen/poster.json'
import Icon from '../components/AppIcon.vue'
import Train from './Train.vue'
import Palette from './Palette.vue'

const emit = defineEmits<{ apply: [] }>()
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
function replace(raw: unknown, name: string, prompt = '') {
  try {
    const enhanced =
      !!prompt ||
      (raw &&
        typeof raw === 'object' &&
        ('compositional_deconstruction' in raw || 'instruction_caption' in raw))
    const result = enhanced ? captionLayout(raw, draft.width, draft.height) : null
    const value = (result ? result.layout : readLayout(raw)) as Layout
    change(() => {
      layoutSource.value = result
        ? {
            prompt: prompt || draft.prompt,
            width: draft.width,
            height: draft.height,
            suggested: result.suggested,
            edit: result.edit,
          }
        : layoutSource.value && {
            ...layoutSource.value,
            imageId: undefined,
            suggested: 0,
            edit: false,
          }
      doc.value = value
      selected.value = value.elements.length ? 0 : -1
      filename.value = name
      setGuide('')
    })
  } catch (e) {
    error.value = String(e)
  }
}
function size(w: number, h: number) {
  try {
    sizeCheck(w, h)
    if (flux.value && Math.max(w, h) > 4096) throw new Error('FLUX.3 supports up to 4096 pixels per side.')
    change(() => Object.assign(doc.value, { width: w, height: h }))
  } catch (e) {
    error.value = String(e)
  }
}
function setSize(e: Event, key: 'width' | 'height') {
  const el = e.target as HTMLInputElement
  const n = el.valueAsNumber
  size(key === 'width' ? n : doc.value.width, key === 'height' ? n : doc.value.height)
  el.value = String(doc.value[key])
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
  drag = { x, y, handle, original: activeBox.value, before, pointer: e.pointerId }
  paper.value!.setPointerCapture(e.pointerId)
}
function move(e: PointerEvent) {
  if (!drag || drag.pointer !== e.pointerId) return
  const [x, y] = point(e)
  const d = drag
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
    remember(d.before)
    if (d.handle === 'draw' && region.value.type === 'text')
      nextTick(() => lettering.value?.focus())
  }
  tool.value = 'select'
}
function key(e: KeyboardEvent) {
  if ((e.target as HTMLElement).matches('input,textarea,select')) return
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
  // The parent restores the saved text and layout during its own mount.
  nextTick(() => {
    if (openImage()) return
    const prompt = draft.prompt.trim()
    if (draft.structured) return
    if (flux.value && prompt && !prompt.startsWith('{') && layoutSource.value?.prompt !== prompt) {
      replace({ high_level_description: prompt, width: draft.width, height: draft.height }, 'layout.json', prompt)
      return
    }
    if (!prompt.startsWith('{')) return
    const source = layoutSource.value
    if (source?.prompt === prompt) {
      if (source.imageId) return
      if (draft.width !== source.width || draft.height !== source.height) {
        size(draft.width, draft.height)
        source.width = draft.width
        source.height = draft.height
      }
      return
    }
    try {
      replace(JSON.parse(prompt), 'enhanced.json', prompt)
    } catch {
      error.value = 'Invalid prompt JSON. Your previous layout is unchanged.'
    }
  })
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
function apply(fresh: boolean) {
  try {
    useLayout(fresh)
    emit('apply')
  } catch (e) {
    error.value = String(e)
  }
}
function select(index: number) {
  selected.value = index
  tool.value = 'select'
}
</script>
<template>
  <div class="editor" @focusin="begin" @focusout="finish">
    <div class="ed-toolbar island">
      <strong>Layout editor</strong>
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
      <button
        class="desk-text-button"
        @click="replace({ width: doc.width, height: doc.height }, 'layout.json')"
      >
        New
      </button>
      <button class="desk-text-button" @click="replace(poster, 'poster.json')">Example</button>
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
          Edit from original ↗
        </button>
      </template>
      <button
        v-else-if="draft.referenceIds.length"
        class="btn btn-secondary"
        :disabled="saving || !!relating"
        @click="apply(false)"
        title="Keep the current input pictures and edit settings"
      >
        Keep inputs ↗
      </button>
      <button
        class="btn btn-primary"
        :disabled="saving || !!relating"
        @click="apply(true)"
        title="Create from the layout without any input pictures"
      >
        Generate from layout ↗
      </button>
    </div>
    <aside class="ed-left island">
      <section>
        <h3>Canvas <small>Pixels</small></h3>
        <div class="ed-size">
          <label
            >Width<input
              class="form-control"
              type="number"
              step="16"
              :value="doc.width"
              @change="setSize($event, 'width')"
          /></label>
          <button
            title="Swap dimensions"
            class="desk-icon-button"
            @click="size(doc.height, doc.width)"
          >
            <Icon name="swap" />
          </button>
          <label
            >Height<input
              class="form-control"
              type="number"
              step="16"
              :value="doc.height"
              @change="setSize($event, 'height')"
          /></label>
        </div>
        <Resolution :limit="flux ? 4096 : 8192" :width="doc.width" :height="doc.height" @resize="size" />
        <select
          aria-label="Canvas presets"
          class="form-select"
          :value="doc.width + 'x' + doc.height"
          @change="
            size(
              ...(($event.target as HTMLSelectElement).value.split('x').map(Number) as [
                number,
                number,
              ])
            )
          "
        >
          <option disabled value="">Presets</option>
          <option
            v-for="p in [
              '1024x1024',
              '2048x2048',
              '3072x3072',
              '4096x4096',
              '768x1024',
              '1024x768',
              '1344x768',
              '768x1344',
              '1536x1024',
              '1024x1536',
            ]"
            :key="p"
            :value="p"
          >
            {{ p.replace('x', ' × ') }}
          </option>
        </select>
      </section>
      <section>
        <h3>Scene</h3>
        <p v-if="layoutSource?.edit" class="caption-note">
          Edit instructions converted to a scene. Return to text for the original edit prompt.
        </p>
        <small v-if="flux">Link a description to a region with &lt;obj_1&gt;, &lt;obj_2&gt; and so on.</small>
        <label
          >Description<textarea
            rows="4"
            class="form-control"
            v-model="doc.high_level_description"
          />
        </label>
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
    </aside>
    <section class="ed-stage">
      <div class="ed-tools island">
        <button
          v-for="[id, label] in tools"
          :key="id"
          :aria-pressed="tool === id"
          @click="tool = id"
        >
          <b>{{ id === 'text' ? 'T' : id === 'obj' ? '□' : '↖' }}</b> {{ label }}
        </button>
        <button :aria-pressed="grid" @click="grid = !grid">Grid</button>
        <button :aria-pressed="snap" title="Snap to a 25-unit grid" @click="snap = !snap">
          Snap
        </button>
        <select v-if="flux && !draft.init && draft.referenceIds.length && (!source || layoutSource?.referenceId)"
          class="form-select" aria-label="Layout view" v-model.number="sourceIndex">
          <option :value="-1">Target layout</option>
          <option v-for="(_, i) in selectedReferences" :key="i" :value="i">Source {{ i + 1 }}</option>
        </select>
        <button v-if="!layoutSource?.imageId && !donor" @click="guideInput?.click()">Overlay</button>
      </div>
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
      <div class="ed-info">
        <span v-if="donor">Draw the source box, then switch to Target layout to position it.</span>
        <span v-else-if="source"
          >{{ picked }} / {{ doc.elements.length }} crops ·
          {{
            adjusting ? 'Adjust or draw boxes on the original' : 'Drag a box to rearrange pixels'
          }}</span
        >
        <span v-else>{{
          tool !== 'select'
            ? 'Drag to draw a region'
            : layoutSource?.suggested
              ? 'Suggested positions · drag to adjust'
              : 'Preview · objects are placeholders'
        }}</span
        ><span>{{ doc.width }} × {{ doc.height }}</span>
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
              <template v-if="!guide && !source && !donor">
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
      <div class="ed-info">
        <span v-if="layoutSource?.imageId">{{
          !source
            ? 'Source unavailable in Gallery.'
            : showMask && !adjusting
              ? 'Teal shows the edit area on the original.'
              : 'Cutout preview only. Edits start from the original.'
        }}</span
        ><span v-else>Arrow keys move · Shift for larger steps</span
        ><button v-if="layoutSource?.imageId" class="desk-text-button" @click="detach">
          Layout only</button
        ><button v-else-if="current" class="desk-text-button" @click="trace">Trace result</button>
        <button
          v-if="current?.hasLayout && options.grounding && layoutSource?.imageId !== current.id"
          class="desk-text-button"
          title="Detect regions in the rendered image instead of using the saved boxes"
          @click="locate(current)"
        >
          Detect regions
        </button>
      </div>
    </section>
    <aside class="ed-right island">
      <section>
        <h3>Regions · {{ doc.elements.length }} <small>Prompt order</small></h3>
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
      <template v-if="region">
        <section>
          <h3>
            Region details <small>{{ String(selected + 1).padStart(2, '0') }}</small>
          </h3>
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
      <section v-else>Select a region, or choose Text or Object and drag on the canvas.</section>
    </aside>
  </div>
</template>

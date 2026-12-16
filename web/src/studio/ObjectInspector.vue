<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { computed, ref, watch, onMounted, onUnmounted } from 'vue'
import { layout as doc, draft, flux, options, relate, relating, relationJob, cancelling,
  cancelJob, gpuBlocked, type Region } from './desk'
import { canLink, detachRegion, unlink } from './relationships'
import { transform, pixels } from './geometry.js'
import { sourceNumber } from './pictureLabels'
import { roundGrid } from './schema.js'
import Palette from './Palette.vue'
import { storeToRefs } from 'pinia'
import { useEditorStore } from './store/editor'

const props = defineProps<{ paper?: HTMLElement; source: boolean; donor: boolean; sourceIndex: number }>()
const boxValue = defineModel<number[]>('box', { required: true })
const emit = defineEmits<{ select: [index: number] }>()
const session = useEditorStore()
const { selected, region } = storeToRefs(session)
const { change, finish, duplicate, remove } = session
const lettering = ref<HTMLTextAreaElement>()
const px = computed(() =>
  region.value ? pixels(boxValue.value, doc.value.width, doc.value.height) : []
)
function setPixel(i: number, e: Event) {
  const el = e.target as HTMLInputElement
  if (Number.isFinite(el.valueAsNumber)) {
    const v = roundGrid((1000 * el.valueAsNumber) / (i % 2 ? doc.value.height : doc.value.width))
    const [y, x, b, r] = boxValue.value
    change(() => {
      boxValue.value = [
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
const inspector = ref<HTMLDialogElement>()
const inspecting = ref(false)
let rollback: (() => void) | undefined
function positionInspector() {
  const panel = inspector.value
  const anchor = props.paper?.querySelector('.box.chosen')
  if (!panel?.open || !anchor) return
  const r = anchor.getBoundingClientRect()
  const w = panel.offsetWidth
  const right = window.innerWidth - r.right
  const below = window.innerHeight - r.bottom
  const horizontal = Math.max(right, r.left) >= w + 22
  const x = horizontal ? (right > r.left ? r.right + 14 : r.left - w - 14) : (r.left + r.right - w) / 2
  const fit = (value: number, max: number) => Math.max(8, Math.min(value, max - 8)) + 'px'
  if (window.innerWidth < 850) {
    // Keep a strip of canvas visible above the inspector even on a phone.
    panel.style.maxHeight = '62dvh'
    panel.style.top = 'auto'
    panel.style.bottom = '8px'
    panel.style.left = fit((window.innerWidth - w) / 2, window.innerWidth - w)
    return
  }
  // On tablets the space beside a wide box can be shared with the
  // object list. Keep the visible rows reachable as the sidebar scrolls.
  const list = document.querySelector('.scene-controls .layers')?.getBoundingClientRect()
  let top = 8, bottom = window.innerHeight - 8
  if (list && x < list.right && x + w > list.left && list.top < bottom && list.bottom > top) {
    if (list.top > window.innerHeight - list.bottom) bottom = Math.max(top + 210, list.top - 8)
    else top = Math.min(bottom - 210, list.bottom + 8)
  }
  panel.style.maxHeight = (bottom - top) + 'px'
  panel.style.bottom = ''
  const h = panel.offsetHeight
  const y = horizontal ? (r.top + r.bottom - h) / 2 : (below > r.top ? r.bottom + 14 : r.top - h - 14)
  panel.style.left = fit(x, window.innerWidth - w)
  panel.style.top = Math.max(top, Math.min(y, bottom - h)) + 'px'
}
// Commit on the original pointerdown, before the next control handles it.
// Leave the event intact so the same gesture can start a drag.
function outside(event: Event) {
  const panel = inspector.value
  if (panel?.open && !event.composedPath().includes(panel)) closeInspector()
}
function escape(event: KeyboardEvent) {
  if (!inspector.value?.open || event.key !== 'Escape' || event.defaultPrevented) return
  event.preventDefault()
  event.stopPropagation()
  closeInspector(true)
}
const resizePanel = new ResizeObserver(positionInspector)
onMounted(() => {
  resizePanel.observe(inspector.value!)
  window.addEventListener('resize', positionInspector)
  document.addEventListener('scroll', positionInspector, true)
  document.addEventListener('pointerdown', outside, true)
  document.addEventListener('focusin', outside, true)
  document.addEventListener('keydown', escape)
})
onUnmounted(() => {
  resizePanel.disconnect()
  window.removeEventListener('resize', positionInspector)
  document.removeEventListener('scroll', positionInspector, true)
  document.removeEventListener('pointerdown', outside, true)
  document.removeEventListener('focusin', outside, true)
  document.removeEventListener('keydown', escape)
})
watch([selected, doc], positionInspector, { deep: true, flush: 'post' })
function closeInspector(cancel = false) {
  finish()
  inspecting.value = false
  inspector.value?.close()
  if (cancel) rollback?.()
  rollback = undefined
}
function open() {
  const box = props.paper?.querySelector('.chosen')
  box?.scrollIntoView({block: window.innerWidth < 850 ? 'center' : 'nearest'})
  if (inspector.value && !inspector.value.open) {
    rollback = session.checkpoint()
    inspecting.value = true
    inspector.value.show()
    inspector.value.scrollTop = 0
    if (window.innerWidth < 850 && box) {
      window.scrollBy(0, box.getBoundingClientRect().top - 76)
    }
  }
  positionInspector()
}
defineExpose({ open, closeInspector, focusText: () => lettering.value?.focus() })
</script>

<template>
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
            <select class="form-select" :value="sourceNumber(region, draft)"
              @change="region.referenceId = draft.referenceIds[Number(($event.target as HTMLSelectElement).value)]">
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
          @click="emit('select', i)"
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
        <small>Bounding box · {{ boxValue.join(', ') }}</small>
      </section>
    </template>
    <div class="pop-actions">
      <button class="desk-text-button" @click="duplicate">Duplicate</button>
      <button class="desk-text-button" @click="closeInspector(); remove()">Delete</button>
    </div>
    </aside>
  </dialog>
</template>

// SPDX-License-Identifier: Apache-2.0
import { defineStore } from 'pinia'
import { computed, ref, shallowRef, watch } from 'vue'
import { draft, layout, layoutSource, originalJSON, parked, type Layout } from './draft'
import { bindLayout, prunePictures, remapRegions } from '../pictureLabels'
import { detachRegion, duplicateRegion, reorderRegions } from '../relationships'
import { transform } from '../geometry.js'
import { readLayout } from '../schema.js'

// Both tools use the same bounded, branching history. The caller chooses
// the scope, so a prompt edit doesn't displace the last geometry operation.
function history<T>() {
  type Step = { before: T; after: T }
  const undo = shallowRef<Step[]>([])
  const redo = shallowRef<Step[]>([])
  function record(before: T, after: T) {
    undo.value = [...undo.value.slice(-79), { before, after }]
    redo.value = []
  }
  function travel(forward: boolean, apply: (from: T, to: T) => void) {
    const [source, target] = forward ? [redo, undo] : [undo, redo]
    const step = source.value.at(-1)
    if (!step) return
    if (forward) apply(step.before, step.after)
    else apply(step.after, step.before)
    source.value = source.value.slice(0, -1)
    target.value = [...target.value, step]
  }
  function clear() {
    undo.value = []
    redo.value = []
  }
  return { undo, redo, record, travel, clear }
}

export const useEditorStore = defineStore('editor', () => {
  const selected = ref(-1)
  const region = computed(() => layout.value.elements[selected.value])
  const tool = ref<'select' | 'text' | 'obj'>('select')
  const grid = ref(false)
  const snap = ref(false)
  const showResult = ref(false)
  const adjusting = ref(false)
  const maskOverride = ref<boolean>()
  // A backdrop is a visual aid. It never changes input order or assigns a FLUX crop.
  const backdropId = ref('')
  const backdropIndex = computed({
    get: () => Math.max(0, draft.referenceIds.indexOf(backdropId.value)),
    set: (index: number) => { backdropId.value = draft.referenceIds[index] ?? '' },
  })
  const hideBackdrop = ref(false)
  const sourceId = ref('')
  const sourceIndex = computed({
    get: () => draft.referenceIds.indexOf(sourceId.value),
    set: (index: number) => { sourceId.value = draft.referenceIds[index] ?? '' },
  })
  const batch = ref(1)
  const canvas = computed(() => draft.structured ? layout.value : draft)
  const prompt = computed({
    get: () => draft.structured ? layout.value.high_level_description : draft.prompt,
    set: (value: string) => {
      if (draft.structured) layout.value.high_level_description = value
      else draft.prompt = value
    },
  })
  const rawCaption = computed(() => !draft.structured && originalJSON.value)
  const text = history<string>()
  const scene = history<string>()
  const committed = ref(prompt.value)
  const canUndo = computed(() => !!text.undo.value.length || committed.value !== prompt.value)
  const canRedo = computed(() => !!text.redo.value.length && committed.value === prompt.value)

  function resetPrompt() {
    text.clear()
    committed.value = prompt.value
  }
  function commitPrompt() {
    if (rawCaption.value) return
    if (prompt.value !== committed.value) text.record(committed.value, prompt.value)
    committed.value = prompt.value
  }
  function movePrompt(forward: boolean) {
    commitPrompt()
    text.travel(forward, (_, to) => {
      prompt.value = prunePictures(to, draft.referenceIds)
      committed.value = prompt.value
    })
  }
  watch(() => draft.referenceIds.slice(), ids => {
    if (!ids.includes(backdropId.value)) backdropId.value = ''
    hideBackdrop.value = false
    committed.value = prunePictures(committed.value, ids)
  })
  watch([() => draft.structured, originalJSON], ([, raw], [, wasRaw]) => {
    // Parking and resuming keep the same caption and both history branches.
    if (raw !== wasRaw || prompt.value !== committed.value) resetPrompt()
  })

  function snapshot() {
    const { referenceIds, model, init } = draft
    return JSON.stringify([layout.value, selected.value, layoutSource.value, { referenceIds, model, init }])
  }
  function record(before: string) {
    const after = snapshot()
    if (before === after) return
    scene.record(before, after)
    if (JSON.parse(before)[0].high_level_description !== layout.value.high_level_description)
      resetPrompt()
  }
  let pending = ''
  function beginField(event: FocusEvent) {
    if ((event.target as HTMLElement).matches('input,textarea,select')) begin()
  }
  function begin() {
    if (!pending) pending = snapshot()
  }
  function finish() {
    if (pending) record(pending)
    pending = ''
  }
  function change(action: () => void) {
    finish()
    const before = snapshot()
    action()
    record(before)
  }
  // Apply only fields owned by this transaction. In particular, dragging a
  // box must never restore stale dimensions or a later prompt edit.
  function restore(from: string, to: string) {
    const [old, , oldSource] = JSON.parse(from)
    const [next, index, source, pictures] = JSON.parse(to)
    remapRegions(next, pictures, draft)
    for (const key of Object.keys(next) as (keyof Layout)[]) {
      if (JSON.stringify(old[key]) === JSON.stringify(next[key])) continue
      if (key === 'high_level_description') {
        if (prompt.value !== prunePictures(old[key], draft.referenceIds)) continue
        prompt.value = prunePictures(next[key], draft.referenceIds)
        resetPrompt()
      } else if (key === 'width' || key === 'height') {
        if (layout.value[key] === old[key]) layout.value[key] = next[key]
      } else Object.assign(layout.value, { [key]: next[key] })
    }
    if (JSON.stringify(oldSource) !== JSON.stringify(source)) layoutSource.value = source
    selected.value = index
  }
  function moveLayout(forward: boolean) {
    finish()
    scene.travel(forward, restore)
  }
  // Cancel restores the opening snapshot and both branches, even if an
  // intermediate field edit had already cleared the redo branch.
  function checkpoint() {
    const before = snapshot()
    const undo = scene.undo.value, redo = scene.redo.value
    const textUndo = text.undo.value, textRedo = text.redo.value, caption = committed.value
    return () => {
      pending = ''
      const [doc, index, source] = JSON.parse(before)
      layout.value = doc
      layoutSource.value = source
      selected.value = index
      scene.undo.value = undo
      scene.redo.value = redo
      text.undo.value = textUndo
      text.redo.value = textRedo
      committed.value = caption
    }
  }
  function resetHistory() {
    pending = ''
    sourceId.value = ''
    adjusting.value = false
    maskOverride.value = undefined
    selected.value = layout.value.elements.length ? 0 : -1
    tool.value = 'select'
    scene.clear()
    resetPrompt()
  }
  function pauseScene() {
    commitPrompt()
    finish()
    draft.prompt = layout.value.high_level_description
    draft.width = layout.value.width
    draft.height = layout.value.height
    parked.value = true
    originalJSON.value = false
    draft.structured = false
  }
  function openScene() {
    if (!draft.structured) {
      commitPrompt()
      const fields = { width: draft.width, height: draft.height, high_level_description: draft.prompt }
      if (parked.value) Object.assign(layout.value, fields)
      else {
        layout.value = readLayout(fields) as Layout
        layoutSource.value = null
        resetHistory()
      }
      draft.structured = true
      parked.value = false
      originalJSON.value = false
    }
    showResult.value = false
  }
  function installScene(doc: Layout, source: typeof layoutSource.value) {
    change(() => {
      layout.value = doc
      bindLayout(layout.value, draft)
      layoutSource.value = source
      selected.value = doc.elements.length ? 0 : -1
      draft.structured = true
      parked.value = false
      originalJSON.value = false
      showResult.value = false
    })
  }
  function reorder(delta: number) {
    const i = selected.value
    if (!layout.value.elements[i + delta]) return
    change(() => {
      reorderRegions(layout.value, () =>
        layout.value.elements.splice(i + delta, 0, layout.value.elements.splice(i, 1)[0])
      )
      selected.value += delta
    })
  }
  function duplicate() {
    if (!region.value) return
    change(() => {
      const copy = duplicateRegion(layout.value, selected.value)
      copy.bbox = transform(copy.bbox, 24, 24)
      reorderRegions(layout.value, () => layout.value.elements.splice(++selected.value, 0, copy))
    })
  }
  function remove() {
    if (region.value)
      change(() => {
        detachRegion(layout.value, selected.value)
        reorderRegions(layout.value, () => layout.value.elements.splice(selected.value, 1))
        selected.value = Math.min(selected.value, layout.value.elements.length - 1)
      })
  }
  return {
    beginField, reorder, duplicate, remove, sourceId, sourceIndex, adjusting, maskOverride,
    selected, region, tool, grid, snap, batch, showResult, canvas, prompt, rawCaption,
    backdropIndex, hideBackdrop,
    committed, canUndo, canRedo, textUndo: text.undo, textRedo: text.redo,
    undo: scene.undo, redo: scene.redo, commitPrompt, movePrompt, resetPrompt,
    snapshot, record, begin, finish, change, moveLayout, checkpoint,
    resetHistory, pauseScene, openScene, installScene,
  }
})

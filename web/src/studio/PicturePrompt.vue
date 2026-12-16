<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { computed, onMounted, ref, watch } from 'vue'
import { selectedReferences, referenceMedia, draft, canLayout } from './desk'
import { isJson } from './caption'
import { pictureKey, pictureParts, bindPictures } from './pictureLabels'

const value = defineModel<string>({ required: true })
const emit = defineEmits<{ commit: []; submit: []; json: [text: string] }>()
const field = ref<HTMLElement>()
const picking = ref(false)
const pictures = computed(() =>
  selectedReferences.value.map((image, i) => ({
    token: pictureKey(draft.referenceIds[i]),
    name: image?.name || 'Picture ' + (i + 1),
    src: image ? referenceMedia(image) : '',
  })),
)
let caret: Range | undefined

function remember() {
  const selection = window.getSelection()
  if (
    selection?.rangeCount &&
    field.value?.contains(selection.anchorNode) &&
    field.value.contains(selection.focusNode)
  )
    caret = selection.getRangeAt(0).cloneRange()
}
function chip(token: string) {
  const photo = pictures.value.find((p) => p.token === token)
  if (!photo) return document.createTextNode(token)
  const el = document.createElement('span')
  el.contentEditable = 'false'
  el.dataset.picture = token
  el.className = 'picture-chip'
  el.title = 'Replace ' + photo.name
  if (photo.src) {
    const img = document.createElement('img')
    img.src = photo.src
    img.alt = ''
    img.draggable = false
    el.append(img)
  }
  const label = document.createElement('span')
  label.textContent = photo.name
  el.append(label)
  return el
}
function paint() {
  caret = undefined
  picking.value = false
  field.value?.replaceChildren(
    ...pictureParts(value.value).map((t) => chip(t)),
  )
}
function text(root: Node): string {
  return Array.from(root.childNodes, (node) => {
    if (node instanceof HTMLElement && node.dataset.picture) return node.dataset.picture
    if (node.nodeName === 'BR') return '\n'
    if (node instanceof HTMLElement) {
      const newline = node.previousSibling && node.matches('div,p') ? '\n' : ''
      return newline + text(node)
    }
    return node.textContent ?? ''
  }).join('')
}
function input() {
  value.value = text(field.value!)
  remember()
}
function insert(token: string, picture = true) {
  const el = field.value!
  if (!caret || !el.contains(caret.commonAncestorContainer)) {
    caret = document.createRange()
    caret.selectNodeContents(el)
    caret.collapse(false)
  }
  const range = caret
  emit('commit')
  range.deleteContents()
  const node = picture ? chip(token) : document.createTextNode(token)
  range.insertNode(node)
  range.setStartAfter(node)
  range.collapse(true)
  el.focus()
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  picking.value = false
  input()
  emit('commit')
}
function key(event: KeyboardEvent) {
  if (event.isComposing) return
  if (event.key === 'Escape') picking.value = false
  if (event.key === '@') {
    event.preventDefault()
    remember()
    picking.value = true
  }
  if (event.key === 'Enter' && picking.value) {
    event.preventDefault()
    field.value?.parentElement?.querySelector<HTMLButtonElement>('.picture-menu button')?.focus()
    return
  }
  if (event.key === 'Enter') {
    event.preventDefault()
    if (event.ctrlKey || event.metaKey) emit('submit')
    else insert('\n', false)
  }
}
function choose(event: MouseEvent) {
  const target = (event.target as Element).closest('.picture-chip')
  if (!target) {
    remember()
    picking.value = false
    return
  }
  caret = document.createRange()
  caret.selectNode(target)
  picking.value = true
}
function paste(e: ClipboardEvent) {
  const raw = e.clipboardData?.getData('text/plain') ?? ''
  if (canLayout.value && isJson(raw)) emit('json', raw)
  else {
    remember()
    const value = bindPictures(raw, draft)
    insert(value, false)
    if (value !== raw) paint()
  }
}
onMounted(paint)
watch(pictures, paint)
watch(value, (next) => {
  if (field.value && text(field.value) !== next) paint()
})
defineExpose({ insert })
</script>
<template>
  <div
    class="picture-prompt"
    @focusout="
      (e) => {
        if (!(e.currentTarget as HTMLElement).contains(e.relatedTarget as Node)) picking = false
      }
    "
  >
    <div
      id="prompt"
      ref="field"
      role="textbox"
      aria-multiline="true"
      aria-label="Prompt"
      class="desk-prompt form-control"
      contenteditable="true"
      @input="input"
      @keydown="key"
      @keyup="!picking && remember()"
      @click="choose"
      @paste.prevent="paste"
      @drop.prevent
      @blur="
        remember();
        emit('commit')
      "
    />
    <div
      v-if="picking"
      class="picture-menu island"
      @keydown.esc="
        picking = false;
        field?.focus()
      "
    >
      <button
        v-for="p in pictures"
        :key="p.token"
        type="button"
        @mousedown.prevent
        @click="insert(p.token)"
      >
        <img v-if="p.src" :src="p.src" alt="" />{{ p.name }}
      </button>
    </div>
    <small
      >Type @ or click a thumbnail to insert a picture. Click a picture in the prompt to replace
      it.</small
    >
  </div>
</template>

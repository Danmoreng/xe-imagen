<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { onMounted, onUnmounted, ref } from 'vue'
defineProps<{ label: string }>()
const menu = ref<HTMLDetailsElement>()
function outside(e: Event) {
  if (menu.value?.open && !menu.value.contains(e.target as Node)) menu.value.open = false
}
function close(e: MouseEvent) {
  if (menu.value && (e.target as Element).closest('button,a')) menu.value.open = false
}
function escape() {
  if (!menu.value?.open) return
  menu.value.open = false
  menu.value.querySelector('summary')?.focus()
}
onMounted(() => {
  document.addEventListener('pointerdown', outside)
  document.addEventListener('focusin', outside)
})
onUnmounted(() => {
  document.removeEventListener('pointerdown', outside)
  document.removeEventListener('focusin', outside)
})
</script>
<template>
  <details ref="menu" class="action-menu" @keydown.esc.stop="escape">
    <summary :title="label" :aria-label="label">{{ label }} ▾</summary>
    <div class="action-list" @click="close"><slot /></div>
  </details>
</template>

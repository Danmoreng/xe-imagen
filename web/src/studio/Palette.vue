<script setup lang="ts">
import { ref } from 'vue'
const props = defineProps<{ colors: string[]; limit: number }>()
const emit = defineEmits<{ change: [action: () => void] }>()
const next = ref('')
function add() {
  if (!next.value || /^#?[a-f\d]{6}$/i.test(next.value)) {
    emit('change', () =>
      props.colors.push(next.value ? '#' + next.value.slice(-6).toUpperCase() : '#14B8A6')
    )
    next.value = ''
  }
}
</script>
<template>
  <div class="swatches">
    <span v-for="(c, i) in colors" :key="i">
      <input type="color" v-model="colors[i]" :aria-label="'Color ' + (i + 1)" :title="c" />
      <button title="Remove color" @click="emit('change', () => colors.splice(i, 1))">×</button>
    </span>
    <template v-if="colors.length < limit">
      <input
        v-model="next"
        placeholder="#RRGGBB"
        maxlength="7"
        class="form-control"
        aria-label="Hex color"
        pattern="#?[A-Fa-f0-9]{6}"
        @keydown.enter.prevent="add"
      />
      <button class="desk-icon-button" title="Add color" @click="add">+</button>
    </template>
  </div>
</template>

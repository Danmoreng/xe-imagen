<script setup lang="ts">
import { computed } from 'vue'
import { resolutionScale } from './geometry.js'

const props = defineProps<{ width: number; height: number; limit?: number }>()
const emit = defineEmits<{ resize: [width: number, height: number] }>()
const scale = computed(() => resolutionScale(props.width, props.height, props.limit))
function resize(event: Event) {
  const s = scale.value
  if (!s) return
  const n = (event.target as HTMLInputElement).valueAsNumber
  emit('resize', s.x * n, s.y * n)
}
</script>
<template>
  <div class="desk-resolution">
    <div>
      <label for="resolution">Resolution</label>
      <output v-if="scale">{{ width }} × {{ height }} · {{ scale.ratio }}</output>
    </div>
    <input
      id="resolution"
      type="range"
      :min="scale?.min ?? 0"
      :max="scale?.max ?? 1"
      :value="scale?.value ?? 0"
      step="1"
      :disabled="!scale || scale.min === scale.max"
      :aria-valuetext="width + ' by ' + height"
      @input="resize"
    />
    <small v-if="scale && scale.min === scale.max"
      >Only one size fits this ratio. Choose a different aspect ratio to scale.</small
    >
    <small v-if="scale && width * height > 2048 ** 2">Tiled VAE · Large images take longer to render.</small>
    <small v-if="!scale">Choose valid dimensions in steps of 16 pixels.</small>
  </div>
</template>

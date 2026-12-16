<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { flux, layoutSource, layout as doc } from './desk'
import Palette from './Palette.vue'
import Icon from '../components/AppIcon.vue'
import { storeToRefs } from 'pinia'
import { useEditorStore } from './store/editor'

defineProps<{ hasSource: boolean }>()
const emit = defineEmits<{ draw: [kind: 'obj' | 'text']; select: [index: number] }>()
const session = useEditorStore()
const { selected, region } = storeToRefs(session)
const { change, reorder, duplicate, remove } = session
</script>

<template>
  <div class="editor scene-controls" @focusin="session.beginField" @focusout="session.finish">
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
        <button class="desk-text-button" @click="emit('draw', 'obj')">+ Object</button>
        <button class="desk-text-button" @click="emit('draw', 'text')">+ Text</button>
      </div>
      <div class="layers">
        <button
          v-for="(r, i) in doc.elements"
          :key="i"
          :aria-pressed="i === selected"
          @click="emit('select', i)"
        >
          <small>{{ String(i + 1).padStart(2, '0') }}</small
          ><b v-if="hasSource && !r.crop" title="No pixel match">?</b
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
</template>

<script setup lang="ts">
import { studioText as st } from './copy.js';
import AppIcon from '../components/AppIcon.vue';
import { computed, nextTick, ref } from 'vue';

import {
  addReference,
  createMode,
  editingLayout,
  flux,
  activeModel,
  deleteReference,
  draft,
  error,
  galleryReference,
  images,
  media,
  references,
  referenceMedia,
  refreshGallery,
  selectedReferences,
  uploading,
  uploadReferences,
  type ReferenceImage,
} from './desk';

const limit = computed(() => activeModel.value.max_references)
function insertLabel(index: number) {
  if (!flux.value) return emit('insert', `<Picture ${index + 1}>`)
  if (draft.init && index === 0) return emit('insert', 'the starting image')
  emit('insert', `<ref_image_${index - Number(draft.init)}>`)
}
const promptReferenceHint = computed(() => flux.value ? 'Tap a picture to insert its FLUX label. Large references are scaled to fit.' : st('First picture is the edit target. Tap a thumbnail to insert its label.'));
const emit = defineEmits<{ insert: [text: string] }>();
const input = ref<HTMLInputElement | null>(null),
  picker = ref<HTMLDialogElement | null>(null);
const libraryTab = ref('uploads'),
  search = ref(''),
  deleteId = ref(''),
  pickerError = ref('');

const filteredImages = computed(() =>
  images.value.filter((image) =>
    `${image.title} ${image.prompt}`.toLowerCase().includes(search.value.toLowerCase())
  )
);
async function chooseFiles(event: Event) {
  const field = event.target as HTMLInputElement;
  await uploadReferences(Array.from(field.files || []));
  field.value = '';
}
function remove(index: number) {
  draft.referenceIds.splice(index, 1);
}
function move(index: number, direction: number) {
  const next = index + direction;
  if (next < 0 || next >= draft.referenceIds.length) return;
  const ids = [...draft.referenceIds];
  [ids[index], ids[next]] = [ids[next]!, ids[index]!];
  draft.referenceIds = ids;
}
async function openLibrary() {
  pickerError.value = '';
  deleteId.value = '';
  await nextTick();
  picker.value?.showModal();
  try {
    await refreshGallery();
  } catch (e) {
    pickerError.value = (e as Error).message;
  }
}
function select(reference: ReferenceImage) {
  try {
    addReference(reference);
    picker.value?.close();
  } catch (e) {
    pickerError.value = (e as Error).message;
  }
}
async function removeUpload(reference: ReferenceImage) {
  if (deleteId.value !== reference.id) {
    deleteId.value = reference.id;
    return;
  }
  try {
    await deleteReference(reference);
    deleteId.value = '';
  } catch (e) {
    pickerError.value = (e as Error).message;
  }
}
</script>

<template>
  <section class="desk-references" :aria-label="st('Reference images')">
    <div class="desk-reference-toolbar">
      <div class="desk-mode-switch" role="group" :aria-label="st('Generation mode')">
        <button
          type="button"
          :class="{ active: draft.mode === 'generate' }"
          :aria-pressed="draft.mode === 'generate'"
          @click="draft.mode === 'edit' && createMode()"
        >
          {{ st('Create') }}
        </button>
        <button
          type="button"
          :class="{ active: draft.mode === 'edit' }"
          :aria-pressed="draft.mode === 'edit'"
          @click="draft.mode = 'edit'"
        >
          {{ st('Edit') }}
        </button>
      </div>
      <span class="desk-reference-count">{{ draft.referenceIds.length }} / {{ limit }}</span>
      <button
        type="button"
        class="desk-text-button"
        :disabled="uploading || draft.referenceIds.length >= limit"
        title="Upload to the shared server library"
        @click="input?.click()"
      >
        <AppIcon name="upload" />{{ uploading ? st('Uploading…') : st('Upload') }}
      </button>
      <button type="button" class="desk-text-button" :disabled="uploading" @click="openLibrary">
        <AppIcon name="gallery" /> {{ st('Choose') }}
      </button>
      <input
        ref="input"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        hidden
        :aria-label="st('Upload reference images')"
        @change="chooseFiles"
      />
    </div>
    <div v-if="draft.referenceIds.length" class="desk-reference-strip">
      <div
        v-for="(reference, index) in selectedReferences"
        :key="draft.referenceIds[index]"
        class="desk-reference-card"
      >
        <button
          type="button"
          class="desk-reference-picture"
          :title="
            reference
              ? `${reference.name} · ${reference.width} × ${reference.height}`
              : st('Missing reference — remove or upload again')
          "
          @click="insertLabel(index)"
        >
          <img v-if="reference" :src="referenceMedia(reference)" alt="" /><span
            v-else
            class="desk-reference-missing"
            >{{ st('Unavailable') }}</span
          >
          <span
            >{{ st('Picture') }} {{ index + 1
            }}{{ draft.mode === 'edit' && index === 0 ? st(' · Source') : '' }}</span
          >
        </button>
        <div class="desk-reference-actions">
          <button
            type="button"
            :disabled="index === 0"
            :aria-label="st('Move Picture {number} earlier', { number: index + 1 })"
            :title="st('Move earlier')"
            @click="move(index, -1)"
          >
            <AppIcon name="left" /></button
          ><button
            type="button"
            :disabled="index === draft.referenceIds.length - 1"
            :aria-label="st('Move Picture {number} later', { number: index + 1 })"
            :title="st('Move later')"
            @click="move(index, 1)"
          >
            <AppIcon name="right" /></button
          ><button
            type="button"
            :aria-label="st('Remove Picture {number} from this prompt', { number: index + 1 })"
            :title="st('Remove from this prompt')"
            @click="remove(index)"
          >
            <AppIcon name="close" />
          </button>
        </div>
      </div>
    </div>
    <p v-if="editingLayout" class="desk-reference-hint">Original image · Use Create to remove the image and generate from the layout alone.</p>
    <p v-else-if="draft.mode === 'edit' && !draft.referenceIds.length" class="desk-reference-hint">
      {{ st('Upload or choose the image to edit as Picture 1.') }}
    </p>
    <p v-else-if="draft.referenceIds.length" class="desk-reference-hint">
      {{ promptReferenceHint
      }}{{
        draft.mode === 'edit'
          ? st(' Describe what to keep and what to change.')
          : st(' Describe how to use each reference.')
      }}
    </p>
    <dialog
      ref="picker"
      class="desk-reference-picker"
      :aria-label="st('Choose a reference image')"
      @click="$event.target === picker && picker?.close()"
    >
      <p v-if="pickerError" role="alert" class="text-danger">{{ pickerError }}</p>
      <header>
        <div class="desk-mode-switch" role="group" :aria-label="st('Image library')">
          <button
            type="button"
            :class="{ active: libraryTab === 'uploads' }"
            @click="libraryTab = 'uploads'"
          >
            {{ st('Uploads') }}</button
          ><button
            type="button"
            :class="{ active: libraryTab === 'gallery' }"
            @click="libraryTab = 'gallery'"
          >
            {{ st('Gallery') }}
          </button>
        </div>
        <button
          type="button"
          class="desk-icon-button"
          :aria-label="st('Close reference picker')"
          @click="picker?.close()"
        >
          <AppIcon name="close" />
        </button>
      </header>
      <template v-if="libraryTab === 'uploads'">
        <p class="desk-reference-hint">
          {{
            st('Uploads are shared with everyone on this server. Saved recipes keep their references.')
          }}
        </p>
        <div class="desk-reference-library">
          <article v-for="reference in references" :key="reference.id">
            <button
              type="button"
              class="desk-reference-select"
              :disabled="draft.referenceIds.includes(reference.id)"
              @click="select(reference)"
            >
              <img :src="referenceMedia(reference)" :alt="reference.name" loading="lazy" /><span>{{
                draft.referenceIds.includes(reference.id) ? st('Selected') : reference.name
              }}</span></button
            ><small
              >{{ reference.width }} × {{ reference.height }} · {{ reference.uses }}
              {{ st('jobs') }}</small
            ><button
              v-if="!reference.uses"
              type="button"
              class="desk-text-button text-danger"
              @click="removeUpload(reference)"
            >
              {{
                deleteId === reference.id ? st('Remove for everyone?') : st('Delete upload')
              }}</button
            ><button
              v-if="deleteId === reference.id"
              type="button"
              class="desk-text-button"
              @click="deleteId = ''"
            >
              {{ st('Cancel') }}
            </button>
          </article>
        </div>
        <p v-if="!references.length" class="desk-reference-hint">{{ st('No uploads yet.') }}</p>
      </template>
      <template v-else>
        <input
          v-model="search"
          class="form-control"
          :placeholder="st('Search gallery…')"
          :aria-label="st('Search gallery for a reference')"
          @keydown.enter.prevent
        />
        <div class="desk-reference-library">
          <article v-for="image in filteredImages" :key="image.id">
            <button
              type="button"
              class="desk-reference-select"
              :disabled="uploading"
              @click="
                galleryReference(image).then((ok) => {
                  if (ok) picker?.close();
                  else pickerError = error;
                })
              "
            >
              <img :src="media(image, 'thumb')" :alt="image.title" loading="lazy" /><span>{{
                image.title
              }}</span>
            </button>
          </article>
        </div>
      </template>
    </dialog>
  </section>
</template>

<script setup lang="ts">
// SPDX-License-Identifier: Apache-2.0
import { mount } from './mount'
import { ref, watch, computed } from 'vue'
import { activeCount, capacity, queue, running, recent, images, cancelJob, cancelling,
  current, duration, media, modelProfile, progressText, canLayout, type ImageItem } from './desk'
import Icon from '../components/AppIcon.vue'

const showQueue = defineModel<boolean>({ required: true })
const emit = defineEmits<{ view: [image: ImageItem]; layout: [image: ImageItem] }>()
const queueDialog = ref<HTMLDialogElement>()
watch(showQueue, open => {
  if (open) queueDialog.value?.showModal()
  else queueDialog.value?.close()
}, { flush: 'post' })
const historyLimit = ref(30)
const jobHistory = computed(() => {
  // Completed jobs outlive the server's short in-memory queue log.
  const saved = new Map(images.value.map((image) => [image.id, image]))
  const rows: { job?: (typeof recent.value)[number]; result?: ImageItem }[] = recent.value.map(
    (job) => {
      const result = saved.get(job.id)
      saved.delete(job.id)
      return { job, result }
    }
  )
  for (const result of saved.values()) {
    if (rows.length >= historyLimit.value) break
    rows.push({ result })
  }
  return { rows, total: recent.value.length + saved.size }
})
</script>

<template>
  <dialog ref="queueDialog" id="job-queue" class="desk-history-drawer island"
    aria-label="Jobs" @close="showQueue = false"
    @click.self="($event.clientX < queueDialog!.getBoundingClientRect().left) && (showQueue = false)">
    <div class="desk-section-title">
      <span>Server queue · {{ activeCount }} / {{ capacity }}</span>
      <button
        v-if="queue.length"
        class="desk-text-button"
        :disabled="!!cancelling"
        @click="cancelJob('pending')"
      >
        Clear pending
      </button>
      <button class="desk-icon-button" aria-label="Close queue" @click="showQueue = false">
        <Icon name="close" />
      </button>
    </div>
    <div v-if="!activeCount" class="queue-empty">No active jobs</div>
    <div v-for="job in running ? [running, ...queue] : queue" :key="job.id" class="desk-job">
      <span class="desk-job-status" :class="job.state">{{
        job.position ? '#' + job.position : job.state
      }}</span>
      <span class="desk-job-prompt"
        >{{ job.prompt }}
        <small
          >{{
            job.mode === 'relate'
              ? 'Link objects'
              : job.mode === 'ground'
                ? 'Locate regions'
                : job.mode === 'magic'
                  ? 'Enhance · ' + job.decode_mode
                  : (job.model && job.model !== 'ideogram' ? modelProfile(job.model).label + ' · ' : '') + job.mode
          }}
          · {{ job.width }} × {{ job.height }} · Seed {{ job.seed }}</small
        >
        <small v-if="job.id === running?.id"
          >{{ progressText }} · {{ duration(job.elapsed_s) }}</small
        >
      </span>
      <button
        v-if="job.state === 'running' || job.state === 'queued'"
        class="desk-icon-button"
        :disabled="!!cancelling"
        :aria-label="job.position ? 'Remove job ' + job.position : 'Stop active job'"
        :title="job.position ? 'Remove from queue' : 'Stop active job'"
        @click="cancelJob(job)"
      >
        <Icon :name="job.position ? 'close' : 'stop'" />
      </button>
    </div>
    <template v-if="jobHistory.total">
      <div class="desk-section-title">Job history</div>
      <div
        v-for="{ job, result } in jobHistory.rows"
        :key="result?.id ?? job?.id"
        class="desk-job"
        :class="{ selected: result && current?.id === result.id }"
      >
        <template v-if="result">
          <button class="desk-job-select" @click="emit('view', result)">
            <img :src="media(result, 'thumb')" width="44" height="44" loading="lazy" alt="" />
            <span class="desk-job-prompt"
              >{{ result.title }}
              <small
                >{{ result.quantization }} · {{ result.width }} × {{ result.height }} · Seed
                {{ result.seed }} · {{ duration(result.generationTime) }}</small
              >
              <small v-if="result.referenceCacheHits">
                Reference cache · {{ result.referenceCacheHits }} hits
              </small>
            </span>
          </button>
          <button class="desk-text-button" @click="emit('view', result)">View</button>
          <button v-if="canLayout && modelProfile(result.recipe.model).layout !== 'none'" class="desk-text-button" @click="emit('layout', result)">Layout</button>
        </template>
        <template v-else-if="job">
          <span class="desk-job-status" :class="job.state">{{ job.state }}</span>
          <span class="desk-job-prompt"
            >{{ job.prompt }}
            <small
              >{{ job.mode }} · Seed {{ job.seed
              }}{{ job.elapsed_s ? ' · ' + duration(job.elapsed_s) : '' }}</small
            >
            <small v-if="job.error" class="text-danger">{{ job.error }}</small>
          </span>
          <a v-if="job.image" :href="mount + job.image" target="_blank" rel="noopener">PNG</a>
        </template>
      </div>
      <button
        v-if="jobHistory.total > jobHistory.rows.length"
        class="desk-text-button"
        @click="historyLimit += 30"
      >
        Show older jobs
      </button>
    </template>
  </dialog>
</template>

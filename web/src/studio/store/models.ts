// SPDX-License-Identifier: Apache-2.0
import { defineStore, storeToRefs } from 'pinia'
import { pinia } from './pinia'
import { ref, computed } from 'vue'
import { api } from '../storage'

export interface ModelProfile {
  label: string
  sampler: string
  scheduler: string
  steps: number
  cfg: number
  samplers: string[]
  schedulers: string[]
  max_side: number
  max_references: number
  guidance: boolean
  adaptive_cache: boolean
  caption: 'description' | 'layout' | 'none'
  layout?: 'native' | 'prompt' | 'none'
  speed_precision?: string
}

interface MemoryStatus {
  model?: string
  mode: 'none' | 'speed' | 'quality'
  resident_bytes: number
  magic_resident_bytes: number
  encoder_resident_bytes: number
  image_resident_bytes: number
  busy: boolean
  isolated: boolean
  sleeping: boolean
  loading: string
  last_error: string
}

export const useModelsStore = defineStore('models', () => {
  // Older servers and archived recipes may not include a profile.
  function modelProfile(id: string): ModelProfile {
    const spec = options.value.model_profiles?.[id]
    if (spec) return spec
    if (id === 'anima') return {
      label: 'Anima Turbo 1.2b', sampler: 'euler', scheduler: 'simple', steps: 10, cfg: 1,
      samplers: ['euler'], schedulers: ['simple', 'custom'], max_side: 1920, max_references: 0,
      guidance: false, adaptive_cache: false, caption: 'none', layout: 'none', speed_precision: 'BF16 + INT8',
    }
    const klein = id === 'flux3'
    return {
      label: klein ? 'FLUX.3 Image Klein' : id === 'ideogram' ? 'Ideogram 4.6 Dev' : id,
      sampler: 'euler', scheduler: klein ? 'simple' : 'ideogram4', steps: klein ? 16 : 12, cfg: 1,
      samplers: klein ? ['euler', 'er_sde'] : options.value.samplers,
      schedulers: klein ? ['simple', 'custom'] : options.value.schedulers,
      max_side: klein ? 4096 : 8192, max_references: klein ? 10 : 16,
      guidance: !klein, adaptive_cache: id === 'ideogram', caption: klein ? 'description' : 'layout',
    }
  }
  const connected = ref(false)
  const options = ref<{
    models?: string[]
    model_profiles?: Record<string, ModelProfile>
    samplers: string[]
    schedulers: string[]
    magic_prompt?: boolean
    grounding?: boolean
    relationships?: string[]
    persistent?: boolean
    preload?: string
  }>({
    samplers: ['euler'],
    schedulers: ['ideogram4'],
  })
  const status = ref('Connecting…')
  const duration = (s: number) => s.toFixed(1) + ' s'
  const gpu = ref<MemoryStatus>()
  const controlling = ref('')
  const gpuBlocked = computed(() =>
    Boolean(controlling.value || gpu.value?.sleeping || gpu.value?.loading)
  )
  let healthRequest = 0
  async function refreshGpu() {
    const request = ++healthRequest
    try {
      const next = await api('/health')
      if (request === healthRequest) gpu.value = next
    } catch {
      if (request === healthRequest) gpu.value = undefined
    }
  }

  return {
    modelProfile, connected, options, status, duration, gpu, controlling, gpuBlocked, refreshGpu
  }
})

const store = useModelsStore(pinia)
export const {
  connected, options, status, gpu, controlling, gpuBlocked
} = storeToRefs(store)
export const {
  modelProfile, duration, refreshGpu
} = store

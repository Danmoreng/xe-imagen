// SPDX-License-Identifier: Apache-2.0
import { type Link } from '../relationships'
import { reactive, computed, watch, ref } from 'vue'
import { modelProfile, options } from './models'
import { resolutionScale } from '../geometry.js'
import { readLayout } from '../schema.js'
import poster from '../../../../tools/imagegen/poster.json'


export type Region = {
  link?: Link
  crop?: number[]
  remove?: boolean
  copy?: boolean
  reference_index?: number
  type: 'text' | 'obj'
  text: string
  desc: string
  color_palette: string[]
  bbox: number[]
}
export type Layout = {
  width: number
  height: number
  indent: number
  style: 'photo' | 'art_style' | 'none'
  photo: string
  art_style: string
  background: string
  medium: string
  aesthetics: string
  lighting: string
  high_level_description: string
  color_palette: string[]
  elements: Region[]
}
export const defaults = () => ({
  prompt: 'A navy book cover with the title "ORBIT 42" in white, one orange circle below',
  mode: 'generate',
  model: 'ideogram',
  precision: 'quality',
  cacheThreshold: 0,
  width: 1024,
  height: 1024,
  seed: '42',
  steps: 12,
  cfg: 1,
  denoise: 1,
  sampler: 'euler',
  scheduler: 'ideogram4',
  sigmas: '0.99, 0.8, 0.35, 0',
  negative: '',
  snapback: false,
  referenceIds: [] as string[],
  init: false,
  layoutEdit: null as { sourceId: string; copy: boolean; keepDetails: boolean } | null,
  structured: false,
  threshold: 15,
  blur: 8,
  feather: 60,
  shadeMatch: true,
})
export type Draft = ReturnType<typeof defaults>
export type Recipe = Draft & { layout?: Layout }
export const draft = reactive<Draft>(defaults())
export const flux = computed(() => draft.model === 'flux3')
export const activeModel = computed(() => modelProfile(draft.model))
export const canLayout = computed(() => activeModel.value.layout !== 'none')
export const canEdit = computed(() => activeModel.value.max_references > 0)
export const modelChoices = computed(() => {
  const available = options.value.models ?? ['ideogram']
  return available.includes(draft.model) ? available : [...available, draft.model]
})
export function modelDefaults(model: string) {
  const { steps, scheduler, sampler, cfg } = modelProfile(model)
  return { steps, scheduler, sampler, cfg, cacheThreshold: 0, negative: '' }
}
export function checkModelSize(w: number, h: number) {
  const { label, max_side } = activeModel.value
  if (Math.max(w, h) > max_side) throw new Error(label + ' supports up to ' + max_side + ' pixels per side.')
}
function samplerSettings(d: Draft) {
  const { steps, scheduler, sampler, cfg, cacheThreshold, negative, sigmas, precision } = d
  return { steps, scheduler, sampler, cfg, cacheThreshold, negative, sigmas, precision }
}
const presets = new Map<string, ReturnType<typeof samplerSettings>>()
export function chooseModel(model: string) {
  if (draft.model === model) return
  presets.set(draft.model, samplerSettings(draft))
  const initial = {
    ...samplerSettings(defaults()), ...modelDefaults(model),
    precision: model === 'anima' ? 'quality' : draft.precision,
  }
  const profile = modelProfile(model)
  if (profile.layout === 'none' && draft.structured) {
    draft.prompt = layout.value.high_level_description || draft.prompt
    draft.width = layout.value.width
    draft.height = layout.value.height
    draft.structured = false
  }
  if (!profile.max_references) createMode()
  const longest = Math.max(draft.width, draft.height)
  if (!draft.structured && longest > profile.max_side) {
    const grid = resolutionScale(draft.width, draft.height)
    if (grid) {
      // Preserve the exact ratio when it fits. Otherwise round to the nearest 16 px.
      const factor = Math.floor(profile.max_side / Math.max(grid.x, grid.y))
      const fit = (side: number) => 16 * Math.round(side * profile.max_side / (16 * longest))
      draft.width = factor >= grid.min ? grid.x * factor : fit(draft.width)
      draft.height = factor >= grid.min ? grid.y * factor : fit(draft.height)
    }
  }
  if (draft.layoutEdit) draft.init = model !== 'flux3'
  Object.assign(draft, presets.get(model) ?? initial, { model })
}
export function cacheSupported(d: Draft) {
  return modelProfile(d.model).adaptive_cache && d.precision === 'speed' && d.mode === 'generate' && !d.referenceIds.length &&
    d.sampler === 'euler' && d.scheduler === 'ideogram4' && d.cfg === 1 && d.steps >= 3
}
export const hasStart = computed(() => draft.init && draft.referenceIds.length > 0)
export const editingLayout = computed(
  () =>
    draft.structured &&
    draft.mode === 'edit' &&
    (flux.value || hasStart.value) &&
    draft.layoutEdit?.sourceId === draft.referenceIds[0] &&
    (flux.value || draft.referenceIds.length === 1)
)
export function createMode() {
  Object.assign(draft, {
    mode: 'generate',
    referenceIds: [],
    init: false,
    layoutEdit: null,
    snapback: false,
    denoise: 1,
  })
}
// The denoise tail only makes sense when the sampler starts with image latents.
// This also repairs drafts and recipes saved by older Studio versions.
watch(
  () => [
    draft.init,
    draft.referenceIds[0],
    draft.referenceIds.length,
    draft.structured,
    draft.mode,
    draft.scheduler,
    draft.denoise,
    draft.layoutEdit,
  ],
  () => {
    if (!hasStart.value || draft.scheduler === 'custom') draft.denoise = 1
    if (!editingLayout.value) draft.layoutEdit = null
    if (!draft.referenceIds.length) {
      draft.init = false
      draft.snapback = false
    }
  }
)
export const layout = ref<Layout>(readLayout(poster) as Layout)
// Remember the source separately so reopening a caption keeps manual box edits.
export const layoutSource = ref<{
  imageId?: string
  referenceId?: string
  copy?: boolean
  prompt: string
  width: number
  height: number
  suggested: number
  edit: boolean
} | null>(null)
export const guide = ref('')
export const error = ref('')

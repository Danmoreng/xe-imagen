// SPDX-License-Identifier: Apache-2.0
import { computed, reactive, ref, toRaw, watch } from 'vue'
import { imageScene, targetsFor, type Detection } from './cutouts'
import { editInputs, moved, preferDetails } from './layoutEdit'
import { applyLink, linkInput, type Link, type LinkRequest, type Additions } from './relationships'
import { api, gallery, pixels, legacyAvailable, legacyData } from './storage'
import { resolutionScale } from './geometry.js'
import { captionLayout } from './composition.js'
import { readLayout, encodeLayout, sizeCheck } from './schema.js'
import poster from '../../../tools/imagegen/poster.json'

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

// Older servers and archived recipes may not include a profile.
export function modelProfile(id: string): ModelProfile {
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
export const uploading = ref(false)
export const images = ref<ImageItem[]>([])
const selected = ref('')
// Follow only this tab's latest submission until the user chooses a result.
const following = ref<string[]>([])
let selectionVersion = 0
// Edits belong to the open tab, never to the shared, immutable gallery recipe.
const edits = new Map<string, string>()
const editorSnapshot = () =>
  JSON.stringify({ draft, layout: layout.value, layoutSource: layoutSource.value })
let submittedSnapshot = ''
export const current = computed(
  () => images.value.find((i) => i.id === selected.value) ?? images.value[0]
)
export const connected = ref(false)
export const options = ref<{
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
export const status = ref('Connecting…')
export const duration = (s: number) => s.toFixed(1) + ' s'
export interface ReferenceImage {
  id: string
  name: string
  width: number
  height: number
  bytes: number
  created: number
}
export interface ImageItem {
  hasLayout: boolean
  legacy?: boolean
  missingInputs?: boolean
  detections?: Detection[]
  id: string
  title: string
  category: string
  created: number
  width: number
  height: number
  bytes: number
  prompt: string
  seed: string
  steps: number
  cfg: number
  sampler: string
  scheduler: string
  quantization: string
  favorite: boolean
  pinned: boolean
  rating: number
  keywords: string[]
  generationTime: number
  referenceCacheHits?: number
  mode: string
  references: ReferenceImage[]
  recipe: Recipe
}
const uploads = ref<ReferenceImage[]>([])
export const references = computed(() =>
  uploads.value.map((r) => ({
    ...r,
    uses: images.value.filter((i) => i.recipe.referenceIds.includes(r.id)).length,
  }))
)
export const selectedReferences = computed(() =>
  draft.referenceIds.map((id) => uploads.value.find((r) => r.id === id))
)
const urls = new Map<string, string>()
function url(id: string, blob: Blob) {
  if (!urls.has(id)) urls.set(id, URL.createObjectURL(blob))
  return urls.get(id)!
}
function release(id: string) {
  const src = urls.get(id)
  if (src) URL.revokeObjectURL(src)
  urls.delete(id)
}
export const referenceMedia = (r: ReferenceImage, _variant?: string) =>
  '/v1/gallery/references/' + r.id + '.png'
export function media(image: ImageItem, variant = 'preview', _download = false) {
  if (variant === 'settings')
    return url(
      image.id + '-settings',
      new Blob([JSON.stringify(requestFields(image.recipe), null, 2)], { type: 'application/json' })
    )
  return '/v1/gallery/' + (variant === 'thumb' ? 'thumb/' : 'media/') + image.id + '.png'
}
export const library = ref({ revision: '', indexed: 0, failed: 0, semantic: false, device: 'off' })
export const canImport = ref(false)
export const importing = ref(false)
let refreshId = 0
function asItem(row: ImageItem, refs: ReferenceImage[]): ImageItem {
  const recipe: Recipe = defaults()
  for (const [k, v] of Object.entries(recipe)) {
    const value = row.recipe[k as keyof Draft]
    if (typeof value === typeof v && value != null) Object.assign(recipe, { [k]: value })
  }
  if (row.recipe.layout) recipe.layout = row.recipe.layout
  let prompt = recipe.layout?.high_level_description ?? recipe.prompt
  let hasLayout = !!recipe.layout
  if (!recipe.layout && recipe.prompt.trim().startsWith('{')) {
    try {
      const c = captionLayout(JSON.parse(recipe.prompt), recipe.width, recipe.height)
      hasLayout = !c.suggested && (c.layout as Layout).elements.length > 0
      prompt = (c.layout as Layout).high_level_description || recipe.prompt
    } catch {
      /* Keep the original raw prompt for reuse. */
    }
  }
  const { width, height, seed, steps, sampler, scheduler, cfg, mode } = recipe
  return {
    ...row,
    hasLayout,
    recipe,
    prompt,
    title: prompt.slice(0, 68) || 'Untitled layout',
    width,
    height,
    seed,
    steps,
    sampler,
    scheduler,
    cfg,
    mode,
    quantization: recipe.precision === 'quality' ? 'Quality' : 'Speed',
    category:
      recipe.layout || prompt !== recipe.prompt
        ? 'Layouts'
        : recipe.referenceIds.length || row.missingInputs
          ? 'Edits'
          : 'Text prompts',
    references: recipe.referenceIds.flatMap((id) => refs.filter((r) => r.id === id)),
  }
}
export async function refreshGallery() {
  const ticket = ++refreshId
  const {
    images: rows,
    references: refs,
    ...state
  } = (await gallery('')) as typeof library.value & {
    images: ImageItem[]
    references: ReferenceImage[]
  }
  if (ticket !== refreshId) return
  const known = new Map(images.value.map((i) => [i.id, i]))
  uploads.value = refs.sort((a, b) => b.created - a.created)
  images.value = rows
    .sort((a, b) => b.created - a.created)
    .map((row) => {
      const item = asItem(row, refs)
      const old = known.get(item.id)
      if (!old) return item
      if (old.legacy !== row.legacy) release(item.id + '-settings')
      return Object.assign(old, item)
    })
  library.value = state
}
export async function importBrowser() {
  if (
    importing.value ||
    !confirm(
      'Share browser uploads, recipes and annotations with everyone on this server? Your local copies will remain untouched.'
    )
  )
    return
  importing.value = true
  try {
    const old = await legacyData()
    for (const r of old.references) await storeUpload(r.blob, r.name, r.id)
    const ids = new Set(images.value.filter((i) => i.legacy).map((i) => i.id))
    for (const { id, recipe, favorite, pinned, rating, keywords, detections } of old.images) {
      if (ids.has(id))
        await gallery('migrate', {
          id,
          recipe,
          changes: { favorite, pinned, rating, keywords, detections },
        })
    }
    await refreshGallery()
    canImport.value = false
    localStorage.setItem('imagen.imported', '1')
  } catch (e) {
    error.value = String(e)
  } finally {
    importing.value = false
  }
}
export async function annotate(image: ImageItem, changes: Partial<ImageItem>) {
  try {
    await gallery('update', { id: image.id, changes })
    Object.assign(image, changes)
  } catch {
    error.value = 'Could not save gallery changes.'
  }
}
export const deletion = ref<ImageItem | null>(null)
export function requestDelete(item: ImageItem) {
  deletion.value = item
}
export async function confirmDelete() {
  const item = deletion.value
  if (!item) return
  await gallery('remove', { id: item.id })
  edits.delete(item.id)
  images.value = images.value.filter((i) => i.id !== item.id)
  release(item.id)
  release(item.id + '-settings')
  deletion.value = null
}
export function selectResult(image: ImageItem, original = false) {
  selectionVersion++
  following.value = []
  if (selected.value && selected.value !== image.id) {
    const snapshot = editorSnapshot()
    // A submitted variation is a new image, not an edit to the previous one.
    if (snapshot !== submittedSnapshot) {
      edits.set(selected.value, snapshot)
      if (edits.size > 30) edits.delete(edits.keys().next().value!)
    }
  }
  submittedSnapshot = ''
  selected.value = image.id
  const cached = edits.get(image.id)
  edits.delete(image.id)
  setGuide('')
  error.value = ''
  if (image.missingInputs)
    error.value = 'Original inputs unavailable. Import browser data or choose new references.'
  if (cached && !original) {
    const saved = JSON.parse(cached)
    Object.assign(draft, saved.draft)
    layout.value = saved.layout
    layoutSource.value = saved.layoutSource
    return
  }
  const { layout: doc, ...settings } = structuredClone(toRaw(image.recipe))
  Object.assign(draft, { layoutEdit: null }, settings)
  layoutSource.value = null
  layout.value = doc ?? imageScene(image)
  const edit = settings.layoutEdit
  if (doc && edit && editingLayout.value && edit.sourceId.startsWith('ref-')) {
    // The uploaded original outlives its gallery entry. Never use the edited
    // output as the input for a second pass of the same masked edit.
    layoutSource.value = {
      imageId: edit.sourceId.slice(4),
      referenceId: edit.sourceId,
      copy: edit.copy,
      prompt: settings.prompt.trim(),
      width: doc.width,
      height: doc.height,
      edit: true,
      suggested: 0,
    }
  }
}
export function setGuide(src: string) {
  if (guide.value) URL.revokeObjectURL(guide.value)
  guide.value = src
}
export function useLayout(fresh = false) {
  if (!canLayout.value) throw new Error('Layouts are unavailable for this model.')
  sizeCheck(layout.value.width, layout.value.height)
  checkModelSize(layout.value.width, layout.value.height)
  if (fresh) createMode()
  Object.assign(draft, { structured: true, width: layout.value.width, height: layout.value.height })
}
export function addReference(r: ReferenceImage) {
  if (draft.referenceIds.includes(r.id)) throw new Error('Already selected.')
  const limit = activeModel.value.max_references
  if (draft.referenceIds.length >= limit) throw new Error('Choose at most ' + limit + ' pictures.')
  draft.referenceIds.push(r.id)
}
export async function deleteReference(r: ReferenceImage) {
  if (
    busy.value ||
    queue.value.length ||
    images.value.some((i) => i.recipe.referenceIds.includes(r.id))
  )
    throw new Error('This image is in use.')
  await gallery('remove-reference', { id: r.id })
  release(r.id)
  draft.referenceIds = draft.referenceIds.filter((id) => id !== r.id)
  await refreshGallery()
}
async function uploadPng(blob: Blob) {
  if (blob.size > 64 * 1024 * 1024) throw new Error('Choose a picture up to 64 MiB.')
  const bitmap = await createImageBitmap(blob)
  const { width, height } = bitmap
  const limit = blob.size > 11 * 1024 ** 2 ? 2600000 : 4194304
  try {
    if (width * height > 4096 ** 2 || Math.max(width, height) > 8192)
      throw new Error('Use an image up to 16,777,216 pixels.')
    const scale = Math.min(1, Math.sqrt(limit / (width * height)))
    if (scale < 1 || blob.type !== 'image/png') {
      const c = document.createElement('canvas')
      c.width = Math.floor(width * scale)
      c.height = Math.floor(height * scale)
      c.getContext('2d')!.drawImage(bitmap, 0, 0, c.width, c.height)
      blob = await new Promise<Blob>((resolve, reject) =>
        c.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG conversion failed.'))))
      )
    }
  } finally {
    bitmap.close()
  }
  if (blob.size > 11 * 1024 * 1024) throw new Error('Choose a smaller picture (11 MiB PNG limit).')
  return { blob, scaled: width * height > limit }
}
async function storeUpload(input: Blob, name: string, id = crypto.randomUUID() as string) {
  if (uploads.value.some((r) => r.id === id)) return uploads.value.find((r) => r.id === id)!
  const { blob, scaled } = await uploadPng(input)
  if (scaled) name = 'Scaled · ' + name
  const r: ReferenceImage = await gallery('reference', { id, name, png: await b64(blob) })
  if (!uploads.value.some((item) => item.id === id)) uploads.value.unshift(r)
  return r
}
export async function uploadReferences(files: File[]) {
  uploading.value = true
  try {
    for (const file of files) addReference(await storeUpload(file, file.name))
  } catch (e) {
    error.value = String(e)
  } finally {
    uploading.value = false
  }
}
export async function galleryReference(image: ImageItem, edit = false) {
  uploading.value = true
  try {
    const r = await storeUpload(await pixels(media(image)), image.title, 'ref-' + image.id)
    if (edit)
      Object.assign(draft, {
        mode: 'edit',
        structured: false,
        prompt: '',
        referenceIds: [r.id],
        init: false,
        width: image.width,
        height: image.height,
      })
    else addReference(r)
    return true
  } catch (e) {
    error.value = String(e)
    return false
  } finally {
    uploading.value = false
  }
}
function recipeRefs(recipe: Recipe) {
  return recipe.referenceIds.map((id) => {
    const r = uploads.value.find((item) => item.id === id)
    if (!r) throw new Error('Missing reference. Remove it or choose another picture.')
    return r
  })
}
function b64(blob: Blob) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result).split(',')[1])
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(blob)
  })
}
function requestFields(recipe: Recipe) {
  const {
    width,
    height,
    seed,
    steps,
    sampler,
    scheduler,
    cfg,
    negative,
    denoise,
    precision,
    layout,
    referenceIds,
  } = recipe
  const data: Record<string, unknown> = {
    width,
    height,
    seed,
    steps,
    sampler,
    scheduler,
    cfg,
    negative,
    denoise: recipe.init && referenceIds.length && scheduler !== 'custom' ? denoise : 1,
    mode: precision,
  }
  if (recipe.model && recipe.model !== 'ideogram') data.model = recipe.model
  if (cacheSupported(recipe) && recipe.cacheThreshold)
    data.cache_threshold = recipe.cacheThreshold
  if (layout) {
    const structured = JSON.parse(encodeLayout(layout))
    if (recipe.model === 'flux3' && referenceIds.length && !recipe.init) {
      const instructions = [layout.high_level_description.trim()]
      layout.elements.forEach((element, index) => {
        const id = '<obj_' + (index + 1) + '>'
        const [top, left, bottom, right] = element.bbox
        const x = (left + right) / 2, y = (top + bottom) / 2
        const position = (y < 333 ? 'upper ' : y > 667 ? 'lower ' : '') +
          (x < 333 ? 'left' : x > 667 ? 'right' : 'center')
        // The layout table supplies geometry. Also state the intended edit in
        // prose so a strong style reference does not silently donate its title.
        if (element.type === 'text' && element.text && !element.remove)
          instructions.push('Set the lettering of ' + id + ' to read exactly ' + JSON.stringify(element.text) +
            ', replacing any previous lettering in that area.')
        if (!element.crop) {
          instructions.push('Add ' + id + ' at the ' + position + ' of the image.')
          return
        }
        const from = id + ' from <ref_image_' + (element.reference_index ?? 0) + '>'
        const copy = element.copy ?? !!recipe.layoutEdit?.copy
        if (element.remove) instructions.push('Remove ' + from + ' and reconstruct the exposed background.')
        else if (!moved(element)) instructions.push('Keep ' + from + ' in place.')
        else if (copy) instructions.push('Copy ' + from + ' to the ' + position + ' and keep the original.')
        else instructions.push('Relocate ' + from + ' to the ' + position +
          '. Restore the exposed background at its old position without leaving a duplicate.')
        Object.assign(structured.elements[index], {
          crop: element.crop,
          reference_index: element.reference_index ?? 0,
          remove: !!element.remove,
          copy: copy && !element.remove,
        })
      })
      structured.high_level_description = instructions.join(' ').trim()
    }
    data.structured = structured
  } else data.prompt = recipe.prompt
  if (scheduler === 'custom') {
    const values = recipe.sigmas.split(',').map((s) => s.trim())
    if (values.length < 2 || values.some((v) => !v || !Number.isFinite(Number(v))))
      throw new Error('Enter comma-separated sigmas ending in zero.')
    data.sigmas = values.map(Number)
    data.steps = values.length - 1
  }
  if (referenceIds.length && recipe.snapback)
    Object.assign(data, {
      snapback: true,
      change_threshold: recipe.threshold,
      blur: recipe.blur,
      feather: recipe.feather,
      shade_match: recipe.shadeMatch,
    })
  return data
}
// Bound both the HTTP body and the joint attention length. Resample only
// the request copies. Gallery originals and saved input ordering stay intact.
async function inputPngs(recipe: Recipe, inputs: ReferenceImage[]) {
  const flux = recipe.model === 'flux3'
  const profile = modelProfile(recipe.model)
  if (inputs.length > profile.max_references)
    throw new Error(profile.label + ' accepts up to ' + profile.max_references + ' pictures.')
  const area = inputs.reduce((sum, r) => sum + r.width * r.height, 0)
  const bytes = inputs.reduce((sum, r) => sum + r.bytes, 0)
  const scale = flux && !recipe.init && inputs.length > 1
    ? Math.min(1, Math.sqrt(10485760 / area), bytes > 11 * 1024 ** 2 ? Math.sqrt(2700000 / area) : 1)
    : 1
  const pngs: string[] = []
  let total = 0
  for (const r of inputs) {
    let blob = await pixels(referenceMedia(r))
    if (scale < 1) {
      const bitmap = await createImageBitmap(blob)
      const c = document.createElement('canvas')
      const fit = Math.max(scale, 256 / Math.min(bitmap.width, bitmap.height))
      const w = Math.floor(bitmap.width * fit / 16) * 16
      const h = Math.floor(bitmap.height * fit / 16) * 16
      c.width = Math.min(w, 6 * h)
      c.height = Math.min(h, 6 * w)
      c.getContext('2d')!.drawImage(bitmap, 0, 0, c.width, c.height)
      bitmap.close()
      blob = await new Promise<Blob>((resolve, reject) =>
        c.toBlob((b) => (b ? resolve(b) : reject(new Error('Reference conversion failed.'))))
      )
    }
    total += blob.size
    const limit = flux ? 11 : 12
    if (total > limit * 1024 ** 2) throw new Error('Reduce the combined PNG size to under ' + limit + ' MiB.')
    pngs.push(await b64(blob))
  }
  return pngs
}
async function payload(recipe: Recipe) {
  const data = requestFields(recipe)
  const inputs = recipeRefs(recipe)
  if (
    recipe.model !== 'flux3' &&
    recipe.layoutEdit &&
    recipe.layout &&
    recipe.init &&
    inputs.length === 1 &&
    recipe.layoutEdit.sourceId === inputs[0].id
  ) {
    return {
      ...data,
      ...(await editInputs(
        await pixels(referenceMedia(inputs[0])),
        recipe.layout,
        recipe.layoutEdit
      )),
    }
  }
  const png = await inputPngs(recipe, inputs)
  if (recipe.init && png.length) data.init_png = png.shift()
  if (png.length) data.reference_png = png
  return data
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
export const gpu = ref<MemoryStatus>()
export const controlling = ref('')
export const gpuBlocked = computed(() =>
  Boolean(controlling.value || gpu.value?.sleeping || gpu.value?.loading)
)
let healthRequest = 0
export async function refreshGpu() {
  const request = ++healthRequest
  try {
    const next = await api('/health')
    if (request === healthRequest) gpu.value = next
  } catch {
    if (request === healthRequest) gpu.value = undefined
  }
}
export async function controlGpu(action: 'load' | 'sleep' | 'wake' | 'unload') {
  if (busy.value || controlling.value || queue.value.length) return
  controlling.value = action
  error.value = ''
  try {
    const load = action === 'load' || (action === 'wake' && options.value.persistent)
    await api('/v1/' + action, load ? { mode: draft.precision, ...(draft.model !== 'ideogram' && { model: draft.model }) } : {})
  } catch (e) {
    error.value = String(e)
  } finally {
    await refreshGpu()
    controlling.value = ''
  }
}

interface DecodePass {
  decode_steps: number
  decode_ms: number
}
export const expansion = ref<{
  original: Recipe
  caption: string
  elapsed: number
  rate: number
} | null>(null)
interface Job {
  model?: string
  descriptions?: Additions
  regions?: Detection[]
  mode: string
  decode_mode?: string
  prompt: string
  position?: number
  width: number
  height: number
  progress: { phase: string; step: number; total: number; pass: number }
  id: string
  caption?: string
  passes?: DecodePass[]
  image?: string
  seed: string
  render_s: number
  elapsed_s: number
  state: string
  error?: string
}
// Bookmarks only restore the originating tab's selection and pending tools.
// Gallery registration is independent of every browser.
type Bookmark = { sourceId?: string; id: string; recipe: Recipe; magic: boolean; created: number }
const tracked = new Map<string, Bookmark>()
const keyPrefix = 'imagen.job.'
const enhancingId = ref('')
export const enhancing = computed(() => !!enhancingId.value)
export const submitting = ref(false)
export const running = ref<Job | null>(null)
export const waitingForGpu = ref(false)
export const queue = ref<Job[]>([])
export const recent = ref<Job[]>([])
export const capacity = ref(16)
export const activeCount = computed(() => queue.value.length + Number(!!running.value))
export const busy = computed(() => submitting.value || activeCount.value > 0)
export const cancelling = ref('')
export const progressText = computed(() => {
  const job = running.value
  if (waitingForGpu.value) return 'Waiting for GPU'
  if (!job) return submitting.value ? 'Queueing…' : queue.value.length ? 'Queued' : status.value
  if (job.state === 'cancelling') return 'Stopping…'
  if (job.state === 'finalizing') return 'Finalizing…'
  const { phase, step, total, pass } = job.progress
  switch (phase) {
    case 'sampling':
      return total ? 'Sampling · ' + step + ' / ' + total : 'Sampling · ' + step + ' evaluations'
    case 'encoding':
      return total ? 'Encoding tile ' + (step + 1) + ' of ' + total : 'Encoding inputs'
    case 'decoding':
      return total ? 'Decoding tile ' + (step + 1) + ' of ' + total : 'Decoding image'
    case 'saving':
      return 'Saving result'
    case 'prefill':
      return 'Reading prompt · Pass ' + pass
    case 'enhancing':
      return 'Pass ' + pass + ' · ' + step + ' tokens'
    case 'loading':
      return 'Preparing model'
    default:
      return 'Preparing…'
  }
})
export const enhancement = computed(() =>
  [running.value, ...queue.value].find((j) => j?.id === enhancingId.value)
)

// Relationship jobs belong to this editor tab, never to another tab's layout.
const relationKey = 'imagen.relate'
export const relating = ref<(LinkRequest & { id: string }) | null>(null)
// An open editor records the update in its undo history. When the user
// switches tabs, the same validated result still updates the shared draft.
export const linkTransaction = ref<((action: () => void) => void) | null>(null)
export const relationJob = computed(() =>
  [running.value, ...queue.value].find((j) => j?.id === relating.value?.id)
)
export async function relate(subject: number, target: number, relationship: string) {
  if (relating.value || gpuBlocked.value) return
  error.value = ''
  const request = { subject, target, relationship, snapshot: JSON.stringify(layout.value) }
  relating.value = { ...request, id: '' }
  try {
    const job = await api('/v1/relate', linkInput(request))
    relating.value = { ...request, id: job.id }
    try {
      sessionStorage.setItem(relationKey, JSON.stringify(relating.value))
    } catch {
      /* Continue in this tab. */
    }
    void refreshQueue()
  } catch (e) {
    relating.value = null
    error.value = String(e)
  }
}
async function collectRelation() {
  const task = relating.value
  if (!task?.id) return
  const response = await fetch('/v1/images/' + task.id)
  if (!response.ok && response.status !== 404) throw new Error('Relationship job unavailable')
  const job: Job = await response.json()
  if (['queued', 'running', 'cancelling', 'finalizing'].includes(job.state)) return
  if (job.state === 'complete' && job.descriptions) {
    if (JSON.stringify(layout.value) !== task.snapshot)
      error.value = 'Layout changed. Your edits were kept. Select the relationship again to retry.'
    else {
      const additions = job.descriptions
      const apply = () => applyLink(layout.value, task, additions)
      if (linkTransaction.value) linkTransaction.value(apply)
      else apply()
    }
  } else if (job.state !== 'cancelled')
    error.value = job.error || 'Could not link objects. Please retry.'
  relating.value = null
  sessionStorage.removeItem(relationKey)
}

export const groundId = ref('')
export const groundJob = computed(() =>
  [running.value, ...queue.value].find((j) => j?.id === groundId.value)
)
export const detected = ref<{ image: ImageItem; regions: Detection[] } | null>(null)
export const locating = ref(false)

export async function locate(image: ImageItem) {
  if (locating.value || groundId.value || submitting.value) return
  error.value = ''
  if (image.detections?.length) {
    detected.value = { image, regions: image.detections }
    return
  }
  locating.value = true
  try {
    const targets = targetsFor(imageScene(image))
    const job = await api('/v1/ground', {
      targets,
      reference_png: await b64((await uploadPng(await pixels(media(image)))).blob),
    })
    remember(job, structuredClone(toRaw(image.recipe)), false, image.id)
  } catch (e) {
    error.value = String(e)
  } finally {
    locating.value = false
    void refreshQueue()
  }
}

export async function editOriginal(image: ImageItem | ReferenceImage) {
  sizeCheck(layout.value.width, layout.value.height)
  const before = JSON.stringify([layout.value, layoutSource.value])
  const saved = 'name' in image
  const r = saved
    ? image
    : await storeUpload(await pixels(media(image)), image.title, 'ref-' + image.id)
  if (
    !layoutSource.value ||
    (saved ? layoutSource.value.referenceId : layoutSource.value.imageId) !== image.id ||
    JSON.stringify([layout.value, layoutSource.value]) !== before
  )
    throw new Error('Layout changed while preparing the edit. Apply again.')
  const prompt = saved ? layoutSource.value.prompt : image.recipe.prompt
  layoutSource.value.prompt = prompt.trim()
  const changed = layout.value.elements.some(moved)
  const previous =
    editingLayout.value && draft.layoutEdit?.sourceId === r.id ? draft.layoutEdit : null
  Object.assign(draft, {
    mode: 'edit',
    prompt,
    init: !flux.value,
    referenceIds: flux.value && previous ? draft.referenceIds : [r.id],
    denoise: flux.value ? 1 : previous ? draft.denoise : changed || draft.scheduler === 'custom' ? 1 : 0.6,
    snapback: false,
    layoutEdit: {
      sourceId: r.id,
      copy: !!layoutSource.value.copy,
      keepDetails: previous?.keepDetails ?? preferDetails(layout.value),
    },
  })
  useLayout()
}

let lastBookmark = 0
function remember(job: Job, recipe: Recipe, magic: boolean, sourceId?: string) {
  // Batch responses can arrive in the same millisecond. Storage key order is arbitrary.
  lastBookmark = Math.max(lastBookmark + 1, Date.now())
  const item = {
    sourceId,
    id: job.id,
    recipe: { ...recipe, seed: job.seed },
    magic,
    created: lastBookmark,
  }
  tracked.set(job.id, item)
  if (magic) enhancingId.value = job.id
  if (sourceId) groundId.value = job.id
  try {
    localStorage.setItem(keyPrefix + job.id, JSON.stringify(item))
  } catch {
    error.value = 'Job accepted. Tab recovery unavailable. Completed images still go to Gallery.'
  }
}

async function collect(item: Bookmark) {
  const { id, recipe, magic } = item
  const response = await fetch('/v1/images/' + id)
  if (response.status === 404) {
    error.value = 'A saved job expired or the server restarted.'
  } else {
    if (!response.ok) throw new Error('Job unavailable')
    const job: Job = await response.json()
    if (['queued', 'running', 'cancelling', 'finalizing'].includes(job.state)) return
    if (job.state === 'complete') {
      if (item.sourceId && job.regions && id === groundId.value) {
        const image = images.value.find((i) => i.id === item.sourceId)
        if (image) {
          await annotate(image, { detections: job.regions })
          detected.value = { image, regions: job.regions }
        } else error.value = 'The source image is no longer in Gallery.'
      }
      if (magic && job.caption && enhancingId.value === id) {
        const steps = job.passes?.reduce((sum, pass) => sum + pass.decode_steps, 0) || 0
        const ms = job.passes?.reduce((sum, pass) => sum + pass.decode_ms, 0) || 0
        expansion.value = {
          original: recipe,
          caption: job.caption,
          elapsed: job.render_s,
          rate: ms ? (1000 * steps) / ms : 0,
        }
      }
      if (job.image) {
        if (!images.value.some((i) => i.id === job.id)) await refreshGallery()
        if (following.value.includes(job.id)) {
          selected.value = job.id
          // A batch assigns a different seed to each result. Leave new typing alone.
          if (editorSnapshot() === submittedSnapshot) {
            draft.seed = job.seed
            submittedSnapshot = editorSnapshot()
          }
        }
      }
      status.value = 'Ready · ' + duration(job.elapsed_s) + ' total'
    } else if (job.state === 'cancelled') {
      status.value = 'Cancelled'
    } else {
      error.value = job.error || 'Generation failed.'
      status.value = 'Job failed'
    }
  }
  if (groundId.value === id) groundId.value = ''
  tracked.delete(id)
  if (following.value.includes(id)) following.value = following.value.filter((key) => key !== id)
  if (enhancingId.value === id) enhancingId.value = ''
  localStorage.removeItem(keyPrefix + id)
}

let timer = 0
let polling = false
let again = false
let stopped = false
async function refreshQueue() {
  if (stopped) return
  if (polling) {
    again = true
    return
  }
  window.clearTimeout(timer)
  polling = true
  const wasBusy = busy.value
  try {
    const snapshot = await api('/v1/queue')
    if (snapshot.gallery) {
      if (snapshot.gallery.revision !== library.value.revision) await refreshGallery()
      else library.value = snapshot.gallery
    }
    running.value = snapshot.running
    waitingForGpu.value = !!snapshot.waiting_for_gpu
    queue.value = snapshot.pending
    recent.value = snapshot.recent
    capacity.value = snapshot.capacity
    if (!connected.value) status.value = 'Ready'
    connected.value = true
    const active = new Set([running.value?.id, ...queue.value.map((j) => j.id)])
    if (relating.value?.id && !active.has(relating.value.id)) {
      try {
        await collectRelation()
      } catch {
        error.value = 'Could not retrieve the relationship. Retrying…'
      }
    }
    for (const item of [...tracked.values()]) {
      if (active.has(item.id)) continue
      try {
        await collect(item)
      } catch {
        error.value = 'Could not retrieve a result. Retrying…'
      }
    }
    if (wasBusy && !busy.value) void refreshGpu()
  } catch {
    connected.value = false
    status.value = 'Reconnecting…'
  } finally {
    polling = false
    if (!stopped)
      timer = window.setTimeout(refreshQueue, again ? 0 : busy.value || relating.value ? 300 : 2000)
    again = false
  }
}
export function stopPolling() {
  stopped = true
  window.clearTimeout(timer)
}
export async function cancelJob(job: Job | 'pending') {
  if (cancelling.value) return
  cancelling.value = job === 'pending' ? 'pending' : job.id
  try {
    await api(job === 'pending' ? '/v1/queue/clear' : '/v1/images/' + job.id + '/cancel', {})
  } catch (e) {
    error.value = String(e)
  } finally {
    await refreshQueue()
    cancelling.value = ''
  }
}

export async function expand() {
  if (activeModel.value.caption === 'none' || gpuBlocked.value || busy.value || !draft.prompt.trim() || draft.structured) return
  error.value = ''
  submitting.value = true
  try {
    const recipe = structuredClone(toRaw(draft))
    const { prompt, width, height, seed } = recipe
    const inputs = recipeRefs(recipe)
    const reference_png = inputs.length ? await inputPngs(recipe, inputs) : undefined
    const job = await api('/v1/expand', {
      ...(recipe.model !== 'ideogram' && { model: recipe.model }),
      prompt,
      width,
      height,
      seed,
      reference_png,
      mode: recipe.precision,
    })
    remember(job, recipe, true)
  } catch (e) {
    error.value = String(e)
  } finally {
    submitting.value = false
    void refreshQueue()
  }
}
export async function generate(batch: number) {
  if (relating.value || enhancing.value || submitting.value || !connected.value || gpuBlocked.value)
    return
  error.value = ''
  submitting.value = true
  try {
    if (!hasStart.value || draft.scheduler === 'custom') draft.denoise = 1
    if (!canEdit.value && (draft.mode === 'edit' || draft.referenceIds.length))
      throw new Error('This model only supports text to image.')
    if (draft.structured) useLayout()
    if (options.value.models && !options.value.models.includes(draft.model))
      throw new Error('This model is unavailable on the server.')
    checkModelSize(draft.width, draft.height)
    sizeCheck(draft.width, draft.height)
    if (!draft.structured && !draft.prompt.trim()) throw new Error('Enter a prompt.')
    if (draft.mode === 'edit' && !draft.referenceIds.length)
      throw new Error('Choose a picture to edit.')
    if (!/^\d{1,20}$/.test(draft.seed) || BigInt(draft.seed) >= 1n << 64n)
      throw new Error('Use an unsigned 64-bit seed.')
    if (!Number.isInteger(batch) || batch < 1 || activeCount.value + batch > capacity.value)
      throw new Error('Queue up to ' + capacity.value + ' jobs including the current render.')
    const base: Recipe = structuredClone(toRaw(draft))
    if (!cacheSupported(base)) base.cacheThreshold = 0
    if (draft.structured) base.layout = structuredClone(toRaw(layout.value))
    const version = selectionVersion
    const snapshot = editorSnapshot()
    const data = await payload(base)
    if (batch > 1) data.batch = batch
    const result = await api('/v1/images', { ...data, studio: base })
    const jobs: Job[] = result.jobs ?? [result]
    for (const job of jobs) remember(job, base, false)
    if (version === selectionVersion) {
      submittedSnapshot = snapshot
      following.value = jobs.map((job) => job.id)
    }
  } catch (e) {
    error.value = String(e)
  } finally {
    submitting.value = false
    void refreshQueue()
  }
}
export async function setup() {
  try {
    const saved = JSON.parse(sessionStorage.getItem('imagen.draft') || 'null')
    if (saved) {
      Object.assign(draft, saved.draft)
      selected.value = saved.selected ?? ''
      following.value = saved.following ?? []
      layout.value = saved.layout
      layoutSource.value = saved.layoutSource ?? null
    }
    watch(
      [draft, layout, layoutSource, selected, following],
      () =>
        sessionStorage.setItem(
          'imagen.draft',
          JSON.stringify({
            draft,
            layout: layout.value,
            layoutSource: layoutSource.value,
            selected: selected.value,
            following: following.value,
          })
        ),
      { deep: true }
    )
    relating.value = JSON.parse(sessionStorage.getItem(relationKey) || 'null')
    await refreshGallery()
    void legacyAvailable().then((available) => (canImport.value = available))
    options.value = await api('/v1/options')
    await refreshGpu()
    if (!saved && draft.model !== 'anima' && options.value.preload === 'speed') draft.precision = 'speed'
    const savedJobs: Bookmark[] = []
    for (const key of Object.keys(localStorage)) {
      if (!key.startsWith(keyPrefix)) continue
      const item = JSON.parse(localStorage.getItem(key) || 'null')
      if (item?.id && key === keyPrefix + item.id) savedJobs.push(item)
    }
    for (const item of savedJobs.sort((a, b) => a.created - b.created)) {
      lastBookmark = Math.max(lastBookmark, item.created)
      tracked.set(item.id, item)
      if (item.magic) enhancingId.value = item.id
      if (item.sourceId) groundId.value = item.id
    }
    await refreshQueue()
  } catch (e) {
    error.value = String(e)
    status.value = 'Unavailable'
  }
}

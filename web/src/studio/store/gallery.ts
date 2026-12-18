// SPDX-License-Identifier: Apache-2.0
import { mount } from '../mount'
import { defineStore, storeToRefs } from 'pinia'
import { pinia } from './pinia'
import { ref, computed, toRaw } from 'vue'
import {
  draft,
  parked,
  originalJSON,
  layout,
  layoutSource,
  type Recipe,
  defaults,
  type Draft,
  type Layout,
  error,
  editingLayout,
  guide,
  canLayout,
  checkModelSize,
  createMode,
  activeModel,
  cacheSupported,
} from './draft'
import { type Detection, imageScene } from '../cutouts'
import { captionLayout } from '../composition.js'
import { gallery, legacyData, pixels } from '../storage'
import { sizeCheck, encodeLayout } from '../schema.js'
import { bindLayout, bindPictures } from '../pictureLabels'
import { moved } from '../layoutEdit'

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

export const useGalleryStore = defineStore('gallery', () => {
  const uploading = ref(false)
  const images = ref<ImageItem[]>([])
  const selected = ref('')
  // Follow only this tab's latest submission until the user chooses a result.
  const following = ref<string[]>([])
  const selectionVersion = ref(0)
  // Edits belong to the open tab, never to the shared, immutable gallery recipe.
  const edits = new Map<string, string>()
  const editorSnapshot = () =>
    JSON.stringify({ draft, layout: layout.value, layoutSource: layoutSource.value, parked: parked.value, originalJSON: originalJSON.value })
  const submittedSnapshot = ref('')
  const current = computed(
    () => images.value.find((i) => i.id === selected.value) ?? images.value[0]
  )
  const uploads = ref<ReferenceImage[]>([])
  const references = computed(() =>
    uploads.value.map((r) => ({
      ...r,
      uses: images.value.filter((i) => i.recipe.referenceIds.includes(r.id)).length,
    }))
  )
  const selectedReferences = computed(() =>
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
  const referenceMedia = (r: ReferenceImage, _variant?: string) =>
    mount + '/v1/gallery/references/' + r.id + '.png'
  function media(image: ImageItem, variant = 'preview', _download = false) {
    if (variant === 'settings')
      return url(
        image.id + '-settings',
        new Blob([JSON.stringify(requestFields(image.recipe), null, 2)], { type: 'application/json' })
      )
    return mount + '/v1/gallery/' + (variant === 'thumb' ? 'thumb/' : 'media/') + image.id + '.png'
  }
  const library = ref({ revision: '', indexed: 0, failed: 0, semantic: false, device: 'off' })
  const canImport = ref(false)
  const importing = ref(false)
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
  async function refreshGallery() {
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
  async function importBrowser() {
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
  async function annotate(image: ImageItem, changes: Partial<ImageItem>) {
    try {
      await gallery('update', { id: image.id, changes })
      Object.assign(image, changes)
    } catch {
      error.value = 'Could not save gallery changes.'
    }
  }
  const deletion = ref<ImageItem | null>(null)
  function requestDelete(item: ImageItem) {
    deletion.value = item
  }
  async function confirmDelete() {
    const item = deletion.value
    if (!item) return
    await gallery('remove', { id: item.id, permanent: true })
    edits.delete(item.id)
    images.value = images.value.filter((i) => i.id !== item.id)
    release(item.id)
    release(item.id + '-settings')
    deletion.value = null
  }
  function isCaption(text: string) {
    if (!text.trimStart().startsWith('{')) return false
    try {
      captionLayout(JSON.parse(text), draft.width, draft.height)
      return true
    } catch { return false }
  }
  function selectResult(image: ImageItem, original = false) {
    selectionVersion.value++
    following.value = []
    if (selected.value && selected.value !== image.id) {
      const snapshot = editorSnapshot()
      // A submitted variation is a new image, not an edit to the previous one.
      if (snapshot !== submittedSnapshot.value) {
        edits.set(selected.value, snapshot)
        if (edits.size > 30) edits.delete(edits.keys().next().value!)
      }
    }
    submittedSnapshot.value = ''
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
      parked.value = saved.parked
      originalJSON.value = saved.originalJSON
      layoutSource.value = saved.layoutSource
      return
    }
    const { layout: doc, ...settings } = structuredClone(toRaw(image.recipe))
    Object.assign(draft, { layoutEdit: null }, settings)
    layoutSource.value = null
    parked.value = false
    originalJSON.value = isCaption(draft.prompt)
    draft.prompt = bindPictures(draft.prompt, draft)
    layout.value = doc ?? imageScene(image)
    bindLayout(layout.value, draft)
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
  function setGuide(src: string) {
    if (guide.value) URL.revokeObjectURL(guide.value)
    guide.value = src
  }
  function useLayout(fresh = false) {
    if (!canLayout.value) throw new Error('Layouts are unavailable for this model.')
    sizeCheck(layout.value.width, layout.value.height)
    checkModelSize(layout.value.width, layout.value.height)
    if (fresh) createMode()
    Object.assign(draft, { structured: true, width: layout.value.width, height: layout.value.height })
  }
  function addReference(r: ReferenceImage) {
    if (draft.referenceIds.includes(r.id)) throw new Error('Already selected.')
    const limit = activeModel.value.max_references
    if (draft.referenceIds.length >= limit) throw new Error('Choose at most ' + limit + ' pictures.')
    draft.referenceIds.push(r.id)
    bindLayout(layout.value, draft)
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
  async function uploadReferences(files: File[]) {
    uploading.value = true
    try {
      for (const file of files) addReference(await storeUpload(file, file.name))
    } catch (e) {
      error.value = String(e)
    } finally {
      uploading.value = false
    }
  }
  async function galleryReference(image: ImageItem, edit = false) {
    uploading.value = true
    try {
      const r = await storeUpload(await pixels(media(image)), image.title, 'ref-' + image.id)
      if (edit) {
        parked.value = false
        originalJSON.value = false
        Object.assign(draft, {
          mode: 'edit',
          structured: false,
          prompt: '',
          referenceIds: [r.id],
          init: false,
          width: image.width,
          height: image.height,
        })
      } else addReference(r)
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

  return {
    uploading, images, selected, following, selectionVersion, editorSnapshot, submittedSnapshot,
    current, references, selectedReferences, release, referenceMedia, media, library, canImport,
    importing, refreshGallery, importBrowser, annotate, deletion, requestDelete, confirmDelete,
    isCaption, selectResult, setGuide, useLayout, addReference, uploadPng, storeUpload,
    uploadReferences, galleryReference, recipeRefs, b64, requestFields, uploads
  }
})

const store = useGalleryStore(pinia)
export const {
  uploading, images, selected, following, selectionVersion, submittedSnapshot, current,
  references, selectedReferences, library, canImport, importing, deletion
} = storeToRefs(store)
export const {
  editorSnapshot, release, referenceMedia, media, refreshGallery, importBrowser, annotate,
  requestDelete, confirmDelete, isCaption, selectResult, setGuide, useLayout, addReference,
  uploadPng, storeUpload, uploadReferences, galleryReference, recipeRefs, b64, requestFields
} = store

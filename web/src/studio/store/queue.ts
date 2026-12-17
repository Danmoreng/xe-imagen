// SPDX-License-Identifier: Apache-2.0
import { mount } from '../mount'
import { defineStore, storeToRefs } from 'pinia'
import { pinia } from './pinia'
import {
  type ReferenceImage,
  images,
  release,
  refreshGallery,
  referenceMedia,
  b64,
  requestFields,
  recipeRefs,
  type ImageItem,
  uploadPng,
  media,
  storeUpload,
  useLayout,
  annotate,
  following,
  selected,
  editorSnapshot,
  submittedSnapshot,
  library,
  selectionVersion,
  canImport,
  isCaption,
  uploading,
} from './gallery'
import { gallery, pixels, api, legacyAvailable } from '../storage'
import {
  draft,
  updatePictures,
  originalJSON,
  parked,
  type Recipe,
  flux,
  error,
  layout,
  layoutSource,
  editingLayout,
  activeModel,
  hasStart,
  canEdit,
  checkModelSize,
  cacheSupported,
} from './draft'
import {
  modelProfile,
  controlling,
  options,
  refreshGpu,
  status,
  gpuBlocked,
  duration,
  connected,
} from './models'
import { editInputs, moved, preferDetails } from '../layoutEdit'
import { ref, computed, toRaw, watch } from 'vue'
import { type Additions, type LinkRequest, linkInput, applyLink } from '../relationships'
import { type Detection, targetsFor, referenceTargets, imageScene } from '../cutouts'
import { useEditorStore } from './editor'
import { bindLayout, bindPictures, renderRecipe, renderPictures } from '../pictureLabels'
import { nearestSize, referenceBox, resolutionScale } from '../geometry.js'
import { sizeCheck } from '../schema.js'

interface DecodePass {
  decode_steps: number
  decode_ms: number
}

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

export const useQueueStore = defineStore('queue', () => {
  async function deleteReference(r: ReferenceImage) {
    if (
      busy.value ||
      queue.value.length ||
      images.value.some((i) => i.recipe.referenceIds.includes(r.id))
    )
      throw new Error('This image is in use.')
    await gallery('remove-reference', { id: r.id })
    release(r.id)
    updatePictures(draft.referenceIds.filter((id) => id !== r.id))
    await refreshGallery()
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
    for (const [index, r] of inputs.entries()) {
      let blob = await pixels(referenceMedia(r))
      // Native reference encoding center-crops down to the grid before validation.
      // An init image is resized to the requested output by the engine instead.
      const invalidCrop = !(recipe.init && index === 0) &&
        !resolutionScale(Math.floor(r.width / 16) * 16, Math.floor(r.height / 16) * 16)
      if (scale < 1 || invalidCrop) {
        const bitmap = await createImageBitmap(blob)
        const c = document.createElement('canvas')
        if (invalidCrop) {
          const size = nearestSize(bitmap.width * scale, bitmap.height * scale, 8192, 2048 ** 2)
          c.width = size.width
          c.height = size.height
          const factor = Math.min(c.width / bitmap.width, c.height / bitmap.height)
          const dw = bitmap.width * factor, dh = bitmap.height * factor
          c.getContext('2d')!.drawImage(bitmap, (c.width - dw) / 2, (c.height - dh) / 2, dw, dh)
        } else {
          const fit = Math.max(scale, 256 / Math.min(bitmap.width, bitmap.height))
          const w = Math.floor(bitmap.width * fit / 16) * 16
          const h = Math.floor(bitmap.height * fit / 16) * 16
          c.width = Math.min(w, 6 * h)
          c.height = Math.min(h, 6 * w)
          c.getContext('2d')!.drawImage(bitmap, 0, 0, c.width, c.height)
        }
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
  async function controlGpu(action: 'load' | 'sleep' | 'wake' | 'unload') {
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

  const expansion = ref<{
    original: Recipe
    caption: string
    elapsed: number
    rate: number
  } | null>(null)
  // Bookmarks only restore the originating tab's selection and pending tools.
  // Gallery registration is independent of every browser.
  type Bookmark = { match?: (regions: Detection[]) => string; sourceId?: string; id: string; recipe: Recipe; magic: boolean; created: number }
  const tracked = new Map<string, Bookmark>()
  const keyPrefix = 'imagen.job.'
  const enhancingId = ref('')
  const enhancing = computed(() => !!enhancingId.value)
  const submitting = ref(false)
  const running = ref<Job | null>(null)
  const waitingForGpu = ref(false)
  const queue = ref<Job[]>([])
  const recent = ref<Job[]>([])
  const capacity = ref(16)
  const activeCount = computed(() => queue.value.length + Number(!!running.value))
  const busy = computed(() => submitting.value || activeCount.value > 0)
  const cancelling = ref('')
  const progressText = computed(() => {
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
  const enhancement = computed(() =>
    [running.value, ...queue.value].find((j) => j?.id === enhancingId.value)
  )

  // Relationship jobs belong to this editor tab, never to another tab's layout.
  const relationKey = 'imagen.relate'
  const relating = ref<(LinkRequest & { id: string }) | null>(null)
  const relationJob = computed(() =>
    [running.value, ...queue.value].find((j) => j?.id === relating.value?.id)
  )
  async function relate(subject: number, target: number, relationship: string) {
    if (relating.value || gpuBlocked.value) return
    error.value = ''
    const request = { subject, target, relationship, snapshot: JSON.stringify(layout.value) }
    relating.value = { ...request, id: '' }
    try {
      const input = linkInput(request)
      input.scene = renderPictures(input.scene, draft)
      const job = await api('/v1/relate', input)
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
    const response = await fetch(mount + '/v1/images/' + task.id)
    if (!response.ok && response.status !== 404) throw new Error('Relationship job unavailable')
    const job: Job = await response.json()
    if (['queued', 'running', 'cancelling', 'finalizing'].includes(job.state)) return
    if (job.state === 'complete' && job.descriptions) {
      if (JSON.stringify(layout.value) !== task.snapshot)
        error.value = 'Layout changed. Your edits were kept. Select the relationship again to retry.'
      else {
        const additions = job.descriptions
        // The editor store lives across tab changes, including while Layout is unmounted.
        useEditorStore(pinia).change(() => applyLink(layout.value, task, additions))
      }
    } else if (job.state !== 'cancelled')
      error.value = job.error || 'Could not link objects. Please retry.'
    relating.value = null
    sessionStorage.removeItem(relationKey)
  }

  const groundId = ref('')
  const groundJob = computed(() =>
    [running.value, ...queue.value].find((j) => j?.id === groundId.value)
  )
  const detected = ref<{ image: ImageItem; regions: Detection[] } | null>(null)
  const locating = ref(false)

  // Keep the completion callback local to this tab. A delayed result must
  // never replace a newer scene, a user's drag, or a different reference.
  async function matchReference(image: ReferenceImage) {
    if (locating.value || groundId.value || !options.value.grounding) return
    const editor = useEditorStore(pinia)
    const scene = layout.value
    const signature = () => JSON.stringify([
      layout.value, draft.structured, draft.model, draft.mode, draft.referenceIds, draft.init,
      editor.backdropIndex, editor.hideBackdrop, editor.sourceId,
    ])
    const before = signature()
    const { targets, indices } = referenceTargets(scene, image.id, draft)
    if (!targets.length) {
      status.value = 'No existing objects to match'
      return
    }
    locating.value = true
    error.value = ''
    try {
      const reference_png = await b64(await pixels(referenceMedia(image)))
      if (before !== signature()) return
      const job = await api('/v1/ground', { targets, reference_png })
      groundId.value = job.id
      tracked.set(job.id, {
        id: job.id, recipe: structuredClone(toRaw(draft)), magic: false, created: Date.now(),
        match(regions) {
          if (layout.value !== scene || before !== signature()) return 'Layout changed · kept your edits'
          const found = new Map<number, number[]>()
          for (const { index, bbox } of regions) {
            if (index === undefined || !Number.isInteger(index) || indices[index] === undefined) continue
            const box = referenceBox(bbox, image, scene)
            if (box) found.set(indices[index], box)
          }
          if (!found.size) return 'No matches · kept the original boxes'
          if ([...found].every(([i, box]) => box.every((v, j) => scene.elements[i].bbox[j] === v)))
            return 'Matched boxes already in place'
          editor.change(() => {
            for (const [i, box] of found) scene.elements[i].bbox = box
            if (layoutSource.value) layoutSource.value.suggested = scene.elements.length - found.size
          })
          return 'Matched ' + found.size + ' of ' + scene.elements.length + ' boxes · Undo to revert'
        },
      })
    } catch (e) {
      error.value = 'Could not match the reference. Your layout is unchanged. ' + String(e)
    } finally {
      locating.value = false
      void refreshQueue()
    }
  }

  async function locate(image: ImageItem) {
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

  async function editOriginal(image: ImageItem | ReferenceImage) {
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
    draft.prompt = bindPictures(draft.prompt, draft)
    bindLayout(layout.value, draft)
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
    const response = await fetch(mount + '/v1/images/' + id)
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
            if (editorSnapshot() === submittedSnapshot.value) {
              draft.seed = job.seed
              submittedSnapshot.value = editorSnapshot()
            }
          }
        }
        status.value = item.match && id === groundId.value
          ? item.match(job.regions ?? [])
          : 'Ready · ' + duration(job.elapsed_s) + ' total'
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
  function stopPolling() {
    stopped = true
    window.clearTimeout(timer)
  }
  async function cancelJob(job: Job | 'pending') {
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

  async function expand() {
    const description = draft.structured ? layout.value.high_level_description : draft.prompt
    if (uploading.value || !connected.value || enhancing.value || activeModel.value.caption === 'none' || gpuBlocked.value || busy.value || !description.trim()) return
    error.value = ''
    submitting.value = true
    try {
      const recipe = structuredClone(toRaw(draft))
      if (recipe.structured) {
        const { high_level_description: prompt, width, height } = layout.value
        Object.assign(recipe, { prompt, width, height })
      }
      renderRecipe(recipe)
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
  async function generate(batch: number) {
    if (uploading.value || relating.value || enhancing.value || submitting.value || !connected.value || gpuBlocked.value)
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
      const version = selectionVersion.value
      const snapshot = editorSnapshot()
      renderRecipe(base)
      const data = await payload(base)
      if (batch > 1) data.batch = batch
      const result = await api('/v1/images', { ...data, studio: base })
      const jobs: Job[] = result.jobs ?? [result]
      for (const job of jobs) remember(job, base, false)
      if (version === selectionVersion.value) {
        submittedSnapshot.value = snapshot
        following.value = jobs.map((job) => job.id)
      }
    } catch (e) {
      error.value = String(e)
    } finally {
      submitting.value = false
      void refreshQueue()
    }
  }
  async function setup() {
    try {
      const saved = JSON.parse(sessionStorage.getItem('imagen.draft') || 'null')
      if (saved) {
        Object.assign(draft, saved.draft)
        selected.value = saved.selected ?? ''
        following.value = saved.following ?? []
        if (saved.layout) layout.value = saved.layout
        parked.value = saved.parked ?? (!draft.structured && !!layout.value.elements.length)
        originalJSON.value = saved.originalJSON ?? isCaption(draft.prompt)
        if (!saved.stablePictures) {
          draft.prompt = bindPictures(draft.prompt, draft)
          bindLayout(layout.value, draft)
        }
        layoutSource.value = saved.layoutSource ?? null
      }
      watch(
        [draft, layout, layoutSource, selected, following, parked, originalJSON],
        () =>
          sessionStorage.setItem(
            'imagen.draft',
            JSON.stringify({
              draft,
              layout: layout.value,
              parked: parked.value, originalJSON: originalJSON.value, stablePictures: true,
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

  return {
    deleteReference, controlGpu, expansion, enhancing, submitting, running, waitingForGpu,
    queue, recent, capacity, activeCount, busy, cancelling, progressText, enhancement, relating,
    relationJob, relate, groundId, groundJob, detected, locating, locate, matchReference,
    editOriginal, stopPolling, cancelJob, expand, generate, setup, enhancingId
  }
})

const store = useQueueStore(pinia)
export const {
  expansion, enhancing, submitting, running, waitingForGpu, queue, recent, capacity,
  activeCount, busy, cancelling, progressText, enhancement, relating,
  relationJob, groundId, groundJob, detected, locating
} = storeToRefs(store)
export const {
  deleteReference, controlGpu, relate, locate, matchReference, editOriginal, stopPolling, cancelJob, expand,
  generate, setup
} = store

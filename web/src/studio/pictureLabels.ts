// SPDX-License-Identifier: Apache-2.0
import { draft, flux, layout } from './store/draft'

export function pictureLabel(index: number, isFlux = flux.value, init = draft.init) {
  if (!isFlux) return '<Picture ' + (index + 1) + '>'
  if (init && !index) return 'the starting image'
  return '<ref_image_' + (index - Number(init)) + '>'
}

export function rewritePictures(text: string, before: string[], after: string[]) {
  // A single replacement pass also handles swapping two pictures.
  return text.replace(/<Picture \d+>|<ref_image_\d+>|the starting image/g, (token) => {
    const i = before.indexOf(token)
    return i < 0 ? token : (after[i] ?? '')
  })
}

export function updatePictures(ids: string[], init = draft.init, isFlux = flux.value) {
  const old = draft.referenceIds
  const indices = old.map((id) => ids.indexOf(id))
  const before = old.map((_, i) => pictureLabel(i))
  const after = indices.map((i) => (i < 0 ? '' : pictureLabel(i, isFlux, init)))
  const update = (s: string) => rewritePictures(s, before, after)
  draft.prompt = update(draft.prompt)
  const scene = layout.value
  scene.high_level_description = update(scene.high_level_description)
  for (const region of scene.elements) {
    region.desc = update(region.desc)
    if (!region.crop || !flux.value) continue
    const next = indices[region.reference_index ?? 0]
    if (next >= 0) region.reference_index = next
    else {
      delete region.crop
      delete region.reference_index
      delete region.remove
      delete region.copy
    }
  }
  draft.referenceIds = ids
  draft.init = init && !!ids.length
}

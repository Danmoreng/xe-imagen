// SPDX-License-Identifier: Apache-2.0
import type { Draft, Layout, Recipe, Region } from './store/draft'

type Pictures = Pick<Draft, 'referenceIds' | 'init' | 'model'>
const external = /<Picture (\d+)>|<ref_image_(\d+)>|the starting image/g
// Internal mentions are delimited by private-use characters. Neither the model
// nor the shared gallery receives these markers or a browser-specific label.
const internal = /\uE000([^\uE001]+)\uE001/g
export const pictureKey = (id: string) => '\uE000' + id + '\uE001'
export const pictureParts = (text: string) => text.split(/(\uE000[^\uE001]+\uE001)/g)

export function bindPictures(text: string, context: Pictures) {
  return text.replace(external, (token, ideogram, flux) => {
    const index = ideogram ? Number(ideogram) - 1 : flux ? Number(flux) + Number(context.init)
      : context.model === 'flux3' && context.init ? 0 : -1
    const id = context.referenceIds[index]
    return id ? pictureKey(id) : token
  })
}

export function prunePictures(text: string, ids: string[]) {
  return text.replace(internal, (token, id) => ids.includes(id) ? token : '')
}

export function renderPictures(text: string, context: Pictures) {
  return text.replace(internal, (_, id) => {
    const index = context.referenceIds.indexOf(id)
    if (index < 0) return ''
    if (context.model !== 'flux3') return '<Picture ' + (index + 1) + '>'
    if (context.init && !index) return 'the starting image'
    return '<ref_image_' + (index - Number(context.init)) + '>'
  })
}

export function sourceNumber(region: Region, context: Pictures) {
  return region.referenceId ? context.referenceIds.indexOf(region.referenceId) : region.reference_index ?? 0
}

export function bindLayout(scene: Layout, context: Pictures) {
  scene.high_level_description = bindPictures(scene.high_level_description, context)
  for (const region of scene.elements) {
    if (!region.crop || region.referenceId || context.model !== 'flux3') continue
    const id = context.referenceIds[region.reference_index ?? 0]
    if (id) {
      region.referenceId = id
      delete region.reference_index
    }
  }
}

export function renderLayout(scene: Layout, context: Pictures) {
  const elements = scene.elements.map(({ referenceId, ...region }) => {
    if (referenceId) {
      const index = context.referenceIds.indexOf(referenceId)
      if (index < 0) throw new Error('Choose a source picture for the crop.')
      region.reference_index = index
    }
    return region
  })
  return { ...scene, elements, high_level_description: renderPictures(scene.high_level_description, context) }
}

export function renderRecipe(recipe: Recipe) {
  recipe.prompt = renderPictures(recipe.prompt, recipe)
  if (recipe.layout) recipe.layout = renderLayout(recipe.layout, recipe)
  return recipe
}

// Object descriptions remain plain editable text. Rebind positions through
// their original IDs for reorders, model changes and history restoration.
export function remapRegions(scene: Layout, before: Pictures, after: Pictures) {
  for (const region of scene.elements) {
    region.desc = renderPictures(bindPictures(region.desc, before), after)
    if (!region.crop || (!region.referenceId && before.model !== 'flux3')) continue
    const id = region.referenceId ?? before.referenceIds[region.reference_index ?? 0]
    if (!id) continue
    if (after.referenceIds.includes(id)) {
      region.referenceId = id
      delete region.reference_index
    } else {
      delete region.referenceId
      delete region.crop
      delete region.reference_index
      delete region.remove
      delete region.copy
    }
  }
}

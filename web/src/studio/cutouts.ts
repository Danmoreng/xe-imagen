// SPDX-License-Identifier: Apache-2.0
import type { ImageItem, Layout, Region } from './desk'
import { bindPictures } from './pictureLabels'
import type { Draft } from './store/draft'
import { captionLayout } from './composition.js'
import { readLayout } from './schema.js'

export type Detection = { bbox: number[]; index?: number; label?: string }

export function imageScene(image: ImageItem): Layout {
  const { width, height, recipe } = image
  if (recipe.layout) {
    // Drop any previous cutout coordinates. This is a new image.
    const elements = recipe.layout.elements.map(({ crop, link, remove, copy, reference_index, ...region }) => region)
    const scene = readLayout({ ...recipe.layout, elements, width, height }) as Layout
    recipe.layout.elements.forEach((r, i) => {
      if (r.link) scene.elements[i].link = JSON.parse(JSON.stringify(r.link))
    })
    return scene
  }
  try {
    return captionLayout(JSON.parse(recipe.prompt), width, height).layout as Layout
  } catch {
    return readLayout({ width, height, high_level_description: recipe.prompt }) as Layout
  }
}

export function targetsFor(scene: Layout) {
  return scene.elements.slice(0, 32).map((r) => {
    const name = r.type === 'text' && r.text ? 'Text ' + JSON.stringify(r.text) : r.desc || 'object'
    return Array.from(name.replaceAll('<|', '').replace(/\s+/g, ' ')).slice(0, 120).join('')
  })
}

// Keep target indices separate from scene indices. New objects, explicit
// source crops and objects from another reference must retain their geometry.
export function referenceTargets(scene: Layout, imageId: string, context: Draft) {
  const targets: string[] = []
  const indices: number[] = []
  for (const [i, region] of scene.elements.entries()) {
    if (region.crop || region.remove) continue
    const desc = (region.type === 'text' && region.text ? 'Text ' + JSON.stringify(region.text) : region.desc)
      .replace(/^(Change|Keep) · /, '').trim()
    if (!desc || /^(add|insert|introduce|create|place a new)\b/i.test(desc)) continue
    const bound = bindPictures(desc, context)
    const mentions = [...bound.matchAll(/\uE000([^\uE001]+)\uE001/g)]
    if (mentions.length && !mentions.some(m => m[1] === imageId)) continue
    const name = bound.replace(/\uE000[^\uE001]+\uE001/g, '').replaceAll('<|', '').replace(/\s+/g, ' ').trim()
    if (!name) continue
    targets.push(Array.from(name).slice(0, 120).join(''))
    indices.push(i)
    if (targets.length === 32) break
  }
  return { targets, indices }
}

export function applyDetections(image: ImageItem, regions: Detection[]) {
  const scene = imageScene(image)
  const targeted = scene.elements.length > 0
  let matched = 0
  for (const { bbox, index, label } of regions) {
    let item: Region
    if (targeted) {
      if (index === undefined || !scene.elements[index]) continue
      item = scene.elements[index]
    } else {
      if (!label) continue
      const isText = image.prompt.includes('"' + label + '"')
      item = {
        type: isText ? 'text' : 'obj',
        text: isText ? label : '',
        desc: label,
        color_palette: [],
        bbox,
      }
      scene.elements.push(item)
    }
    item.bbox = [...bbox]
    item.crop = [...bbox]
    matched++
  }
  return { scene, matched }
}

// Keep the crop independent of the destination. Rounding the extent separately
// from the origin prevents a pure translation from resampling the source.
export function rect(box: number[], w: number, h: number): [number, number, number, number] {
  const [y, x, b, r] = box
  const width = Math.max(1, Math.round(((r - x) * w) / 1000))
  const height = Math.max(1, Math.round(((b - y) * h) / 1000))
  return [
    Math.min(w - width, Math.round((x * w) / 1000)),
    Math.min(h - height, Math.round((y * h) / 1000)),
    width,
    height,
  ]
}

export function composite(
  canvas: HTMLCanvasElement,
  original: HTMLImageElement,
  layout: Layout,
  copy: boolean
) {
  const { width: w, height: h } = layout
  if (canvas.width !== w) canvas.width = w
  if (canvas.height !== h) canvas.height = h
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, w, h)
  ctx.drawImage(original, 0, 0, w, h)
  const changes = layout.elements.filter((r) => r.crop && r.crop.some((v, i) => v !== r.bbox[i]))
  // Stretch neighboring strips into vacated rectangles before placing any
  // cutouts. This only affects the preview and the raw PNG export.
  if (!copy)
    for (const r of changes) {
      const [x, y, width, height] = rect(r.crop!, original.naturalWidth, original.naturalHeight)
      const dest = rect(r.crop!, w, h)
      const above = y >= 2,
        below = y + height + 2 <= original.naturalHeight
      if (above || below) {
        ctx.drawImage(original, x, above ? y - 2 : y + height + 1, width, 1, ...dest)
        if (above && below) {
          ctx.globalAlpha = 0.5
          ctx.drawImage(original, x, y + height + 1, width, 1, ...dest)
          ctx.globalAlpha = 1
        }
      } else if (width < original.naturalWidth) {
        ctx.drawImage(original, x ? x - 1 : x + width, y, 1, height, ...dest)
      }
    }
  for (const r of changes)
    ctx.drawImage(
      original,
      ...rect(r.crop!, original.naturalWidth, original.naturalHeight),
      ...rect(r.bbox, w, h)
    )
}

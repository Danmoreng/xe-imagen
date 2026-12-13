// SPDX-License-Identifier: Apache-2.0
import { rect } from './cutouts'
import type { Layout, Region } from './desk'

export function moved(r: Region): r is Region & { crop: number[] } {
  return !!r.crop && r.crop.some((v, i) => v !== r.bbox[i])
}

function overlaps(a: number[], b: number[]) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

// A subject and its clothing may be separate detections. In that case the
// individual crops cannot safely be pasted as independent layers.
export function preferDetails(layout: Layout) {
  const changes = layout.elements.filter(moved)
  return !changes.some((r, i) =>
    changes
      .slice(0, i)
      .some((other) => overlaps(r.crop, other.crop) || overlaps(r.bbox, other.bbox))
  )
}

function canvas(width: number, height: number) {
  const el = document.createElement('canvas')
  el.width = width
  el.height = height
  const ctx = el.getContext('2d')
  if (!ctx) throw new Error('Unable to allocate the edit canvas.')
  return ctx
}

const png = (ctx: CanvasRenderingContext2D) => {
  const url = ctx.canvas.toDataURL('image/png')
  if (!url.startsWith('data:image/png;base64,')) throw new Error('Unable to encode edit inputs.')
  return url.split(',')[1]
}

function affected(layout: Layout, copy: boolean) {
  const { width: w, height: h } = layout
  const changes = layout.elements.filter(moved)
  return changes.flatMap((r) => (copy ? [r.bbox] : [r.crop, r.bbox])).map((b) => rect(b, w, h))
}
// Use the same path for the preview and the full-resolution snapback mask.
function fillMask(ctx: CanvasRenderingContext2D, boxes: number[][], color: string) {
  ctx.fillStyle = color
  ctx.beginPath()
  for (const [x, y, width, height] of boxes) ctx.rect(x - 8, y - 8, width + 16, height + 16)
  ctx.fill()
}
export function previewMask(
  canvas: HTMLCanvasElement,
  original: HTMLImageElement,
  layout: Layout,
  copy: boolean
) {
  canvas.width = layout.width
  canvas.height = layout.height
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(original, 0, 0, layout.width, layout.height)
  fillMask(ctx, affected(layout, copy), 'rgba(38, 222, 193, 0.32)')
}

function editMasks(layout: Layout, copy: boolean, keepDetails: boolean) {
  const { width: w, height: h } = layout
  const changes = layout.elements.filter(moved)
  const boxes = affected(layout, copy)
  // Match the native mask grid exactly. Include context for the decoder
  // beyond the smaller output mask so boundaries have room to blend.
  const noise = canvas(w / 16, h / 16)
  const pixels = noise.createImageData(w / 16, h / 16)
  const destinations = keepDetails ? changes.map((r) => rect(r.bbox, w, h)) : []
  for (let y = 8, i = 0; y < h; y += 16)
    for (let x = 8; x < w; x += 16, i += 4) {
      let distance = Infinity
      for (const [l, t, width, height] of boxes) {
        distance = Math.min(distance, Math.max(l - x, x - l - width, t - y, y - t - height))
      }
      let amount = Math.min(1, Math.max(0, (40 - distance) / 32))
      // Preserve the center of the placed crop, never the hard cut edge.
      for (const [l, t, width, height] of destinations) {
        const inset = Math.min(x - l, l + width - x, y - t, t + height - y)
        if (inset <= 0) continue
        const fade = Math.min(40, Math.min(width, height) / 4)
        amount = 1 - 0.7 * Math.min(1, Math.max(0, (inset - fade / 2) / fade))
      }
      pixels.data[i] = Math.round(amount * 255)
      pixels.data[i + 3] = 255
    }
  noise.putImageData(pixels, 0, 0)
  const output = canvas(w, h)
  output.fillStyle = 'black'
  output.fillRect(0, 0, w, h)
  fillMask(output, boxes, 'white')
  return {
    noise_mask_png: png(noise),
    mask_png: png(output),
    mask_channel: 'red',
    snapback: true,
    change_threshold: 255,
    blur: 0,
    feather: 18,
    shade_match: false,
  }
}

export async function editInputs(
  blob: Blob,
  layout: Layout,
  options: { copy: boolean; keepDetails: boolean }
) {
  const { width: w, height: h } = layout
  const changes = layout.elements.filter(moved)
  const source = await createImageBitmap(blob)
  const init = canvas(w, h)
  try {
    init.drawImage(source, 0, 0, w, h)
    // Never use the stretched background of the interactive cutout preview.
    if (options.keepDetails)
      for (const r of changes) {
        init.drawImage(source, ...rect(r.crop, source.width, source.height), ...rect(r.bbox, w, h))
      }
  } finally {
    source.close()
  }
  const init_png = png(init)
  init.canvas.width = 0
  if (!changes.length) return { init_png }
  return { init_png, ...editMasks(layout, options.copy, options.keepDetails) }
}

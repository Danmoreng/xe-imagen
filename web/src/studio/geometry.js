// SPDX-License-Identifier: Apache-2.0
import { clamp, roundGrid, sortedBox } from './schema.js'

export function transform(box, dx, dy, handle = 'move') {
  let [y, x, b, r] = box
  if (handle === 'move') {
    dx = clamp(dx, -x, 1000 - r)
    dy = clamp(dy, -y, 1000 - b)
    return [y + dy, x + dx, b + dy, r + dx]
  }
  if (handle.includes('n')) y = clamp(y + dy, 0, b - 1)
  if (handle.includes('s')) b = clamp(b + dy, y + 1, 1000)
  if (handle.includes('w')) x = clamp(x + dx, 0, r - 1)
  if (handle.includes('e')) r = clamp(r + dx, x + 1, 1000)
  return [y, x, b, r]
}
export function drawBox(x, y, px, py) {
  return sortedBox(roundGrid(y), roundGrid(x), roundGrid(py), roundGrid(px))
}
export function pixels(box, width, height) {
  const [y, x, b, r] = box
  return [x * width, y * height, (r - x) * width, (b - y) * height].map((n) => Math.round(n / 1000))
}

// For each possible width the valid heights form one contiguous interval.
// Choose the closest pair in pixels, even at the aspect and area boundaries.
export function nearestSize(width, height, limit = 8192, maxPixels = 4096 ** 2) {
  const maxSide = Math.min(8192, limit)
  let best = { width: 256, height: 256 }
  let distance = Infinity
  for (let w = 256; w <= maxSide; w += 16) {
    const low = Math.max(256, Math.ceil(w / 6 / 16) * 16)
    const high = Math.floor(Math.min(maxSide, 6 * w, maxPixels / w) / 16) * 16
    if (low > high) continue
    const h = clamp(Math.round(height / 16) * 16, low, high)
    const d = (w - width) ** 2 + (h - height) ** 2
    if (d < distance || (d === distance && w * h > best.width * best.height)) {
      best = { width: w, height: h }
      distance = d
    }
  }
  return best
}

// Valid sizes on the engine's 16-pixel grid, with exactly the original ratio.
export function resolutionScale(width, height, limit = 8192) {
  if (
    ![width, height].every((n) => Number.isInteger(n) && n >= 256 && n <= limit && n % 16 === 0) ||
    width * height > 4096 ** 2 ||
    Math.max(width, height) > 6 * Math.min(width, height)
  )
    return null
  let a = width,
    b = height
  while (b) [a, b] = [b, a % b]
  const x = (16 * width) / a,
    y = (16 * height) / a
  const min = Math.ceil(256 / Math.min(x, y))
  const max = Math.floor(Math.min(limit / Math.max(x, y), Math.sqrt(4096 ** 2 / (x * y))))
  return { x, y, min, max, value: a / 16, ratio: x / 16 + ':' + y / 16 }
}

// Grounding returns [top, left, bottom, right] in reference coordinates.
// Reproduce object-fit: contain, including the centered margins on the paper.
export function referenceBox(box, image, canvas) {
  if (!Array.isArray(box) || box.length !== 4 ||
      !box.every(v => Number.isInteger(v) && v >= 0 && v <= 1000)) return null
  if (box.join() === "0,0,1000,1000") return null
  const aspect = (image.width / image.height) / (canvas.width / canvas.height)
  if (!Number.isFinite(aspect) || aspect <= 0) return null
  const scale = [Math.min(1, 1 / aspect), Math.min(1, aspect)]
  const [t, l, b, r] = box.map((v, i) => Math.round(500 + (v - 500) * scale[i % 2]))
  return t < b && l < r ? [t, l, b, r] : null
}

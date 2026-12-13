// SPDX-License-Identifier: Apache-2.0
import { clamp, readLayout } from './schema.js'

// Magic Prompt deliberately omits coordinates. Use simple English position
// hints, then fill unoccupied cells in reading order. Never move a supplied box.
function suggest(elements, width, height) {
  const count = elements.length
  if (!count) return { elements: [], suggested: 0 }
  const used = elements.filter((e) => e.bbox != null).map((e) => e.bbox)
  const result = elements.map((e) => ({ ...e }))
  const missing = []
  result.forEach((element, index) => {
    if (element.bbox != null) return
    const hint = String(element.desc ?? '')
      .toLowerCase()
      .slice(0, 180)
    const horizontal = hint.match(
      /\b(left|right)(?![- ](?:hand|arm|leg|eye|foot|shoulder|aligned))\b/
    )
    const vertical = hint.match(/\b(upper|top|lower|bottom|foreground)\b/)
    const center = /\b(center|centred|centered|middle|centre)\b/.test(hint)
    const x = horizontal
      ? horizontal[1] === 'left'
        ? 0.22
        : 0.78
      : center || vertical
        ? 0.5
        : null
    const y = vertical
      ? ['upper', 'top'].includes(vertical[1])
        ? 0.18
        : 0.82
      : center || horizontal
        ? 0.5
        : null
    missing.push({ index, x, y })
  })
  // A pair of elements can read as a row or column regardless of canvas shape.
  let cols = Math.min(count, Math.max(1, Math.round(Math.sqrt((count * width) / height))))
  if (count === 2 && missing.length === 2) {
    const [a, b] = missing
    const dx = Math.abs((a.x ?? 0.5) - (b.x ?? 0.5))
    const dy = Math.abs((a.y ?? 0.5) - (b.y ?? 0.5))
    if (dx !== dy) cols = dx > dy ? 2 : 1
  }
  const rows = Math.ceil(count / cols)
  // Place explicitly described objects first without changing prompt order.
  missing.sort((a, b) => Number(a.x === null) - Number(b.x === null))
  for (const { index, x, y } of missing) {
    const text = result[index].type === 'text'
    const w = Math.min(text ? 0.82 : 0.7, 0.86 / cols)
    const h = Math.min(text ? 0.16 : 0.68, 0.84 / rows)
    let best,
      score = Infinity
    function consider(cx, cy) {
      const l = clamp(cx - w / 2, 0.04, 0.96 - w),
        t = clamp(cy - h / 2, 0.04, 0.96 - h)
      const box = [t, l, t + h, l + w].map((v) => Math.round(v * 1000))
      let cost = x === null ? 0 : (cx - x) ** 2 + (cy - y) ** 2
      for (const [top, left, bottom, right] of used) {
        const overlap =
          Math.max(0, Math.min(box[2], bottom) - Math.max(box[0], top)) *
          Math.max(0, Math.min(box[3], right) - Math.max(box[1], left))
        cost += (2 * overlap) / (w * h * 1000000)
      }
      if (cost < score) {
        best = box
        score = cost
      }
    }
    // Stay inside distinct cells even when two descriptions mention the same position.
    for (let i = 0; i < cols * rows && score > 0; i++)
      consider(
        cols === 1 && x !== null ? x : ((i % cols) + 0.5) / cols,
        rows === 1 && y !== null ? y : (Math.floor(i / cols) + 0.5) / rows
      )
    result[index].bbox = best
    used.push(best)
  }
  return { elements: result, suggested: missing.length }
}

function editComposition(edit) {
  const elements = [],
    background = []
  for (const [key, label] of [
    ['content_change_instructions', 'Change'],
    ['content_that_stay_the_same', 'Keep'],
  ]) {
    for (const item of edit[key] ?? []) {
      const desc = label + ' · ' + item.desc
      if (item.type?.startsWith('background')) background.push(desc)
      else elements.push({ type: 'obj', desc, bbox: item.bbox })
    }
  }
  const styles = [
    ...(edit.style_change_instructions ?? []).map((i) => 'Change · ' + i.desc),
    ...(edit.style_that_stay_the_same ?? []).map((i) => 'Keep · ' + i.desc),
  ]
  return {
    high_level_description: edit.high_level_instruction,
    background: background.join('\n'),
    elements,
    ...(styles.length ? { style: 'art_style', art_style: styles.join('\n') } : {}),
  }
}

// Convert a caption only on entry to the editor. Plain generation keeps the
// original caption, including any edits made in the review dialog.
export function captionLayout(raw, width, height) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw))
    throw new Error('Expected a layout or caption.')
  if (raw.boxes || raw.elements)
    return { layout: readLayout({ width, height, ...raw }), suggested: 0, edit: false }
  const edit = !!raw.instruction_caption
  const composition = raw.compositional_deconstruction
  if (!edit && !composition && typeof raw.high_level_description !== 'string')
    throw new Error('Expected an Ideogram caption or layout.')
  const style = raw.style_description
  const spec = edit
    ? editComposition(raw.instruction_caption)
    : {
        high_level_description: raw.high_level_description ?? '',
        background: composition?.background ?? raw.background ?? '',
        elements: composition?.elements ?? [],
        ...(style
          ? {
              style: style.photo ? 'photo' : 'art_style',
              photo: style.photo ?? '',
              art_style: style.art_style ?? '',
              lighting: style.lighting ?? '',
              aesthetics: style.aesthetics ?? '',
              medium: style.medium ?? '',
              color_palette: style.color_palette ?? [],
            }
          : {}),
      }
  if (!Array.isArray(spec.elements) || spec.elements.length > 256)
    throw new Error('Use an array of up to 256 caption elements.')
  const { elements, suggested } = suggest(spec.elements, width, height)
  return { layout: readLayout({ ...spec, width, height, elements }), suggested, edit }
}

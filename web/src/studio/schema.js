// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Adapted for Vue from the offline XE Imagen layout editor.
// Keep coordinates in the same integer space as structured.cpp. A canvas
// resize changes pixel units while retaining the composition.
const clamp = (n, low = 0, high = 1000) => Math.min(high, Math.max(low, n))
function roundGrid(n) {
  const x = clamp(n),
    a = Math.floor(x)
  return x - a === 0.5 ? a + (a % 2) : Math.round(x)
}
function sortedBox(y, x, b, r) {
  return [Math.min(y, b), Math.min(x, r), Math.max(y, b), Math.max(x, r)]
}
function check(ok, error) {
  if (!ok) throw new Error(error)
}
function fields(item, allowed) {
  check(item && typeof item === 'object' && !Array.isArray(item), 'Expected a JSON object')
  for (const key of Object.keys(item)) check(allowed.includes(key), 'Unknown field: ' + key)
}
function string(item, key, fallback = '') {
  if (!Object.hasOwn(item, key)) return fallback
  check(typeof item[key] === 'string', key + ' must be a string')
  return item[key]
}
function sizeCheck(w, h) {
  check(
    [w, h].every((n) => Number.isInteger(n) && n >= 256 && n <= 8192 && n % 16 === 0),
    'Use multiples of 16 between 256 and 8192 pixels.'
  )
  check(
    w * h <= 4096 * 4096 && w <= 6 * h && h <= 6 * w,
    'Use at most 16,777,216 pixels and a ratio within 6:1.'
  )
}
function hex(value) {
  check(
    typeof value === 'string' && /^#?[a-f0-9]{6}$/i.test(value),
    'Use a six-digit hex color such as #CD3119.'
  )
  return '#' + value.slice(-6).toUpperCase()
}
function colors(item, limit) {
  check(!('palette' in item && 'color_palette' in item), 'Specify one palette per region.')
  const raw = 'palette' in item ? item.palette : 'color_palette' in item ? item.color_palette : []
  check(Array.isArray(raw), 'Use an array of hex colors.')
  const result = raw.filter((c) => c !== '').map(hex)
  check(result.length <= limit, 'Palette limit is ' + limit + ' colors.')
  return result
}
const sceneKeys = ['high_level_description', 'background', 'aesthetics', 'lighting', 'medium']
function readLayout(raw) {
  const styleKeys = ['style', 'photo', 'art_style']
  fields(raw, [
    ...sceneKeys,
    ...styleKeys,
    'width',
    'height',
    'indent',
    'color_palette',
    'boxes',
    'elements',
  ])
  const { width = 1024, height = 1024, indent = 2 } = raw
  sizeCheck(width, height)
  check(Number.isInteger(indent) && indent >= 0 && indent <= 8, 'Use 0–8 for indentation.')
  const nested = typeof raw.style === 'object'
  const details = nested ? raw.style : raw
  if (nested) {
    fields(details, styleKeys)
    check(!('photo' in raw || 'art_style' in raw), 'Keep style details inside the style object.')
  }
  const style = string(details, 'style', 'none')
  check(['photo', 'art_style', 'none'].includes(style), 'Use photo, art_style or none.')
  const result = { width, height, indent, style, color_palette: colors(raw, 16) }
  for (const key of sceneKeys) result[key] = string(raw, key)
  for (const key of ['photo', 'art_style']) result[key] = string(details, key)

  const pixels = 'boxes' in raw
  check(!(pixels && 'elements' in raw), 'Use either boxes or elements.')
  const list = pixels ? raw.boxes : 'elements' in raw ? raw.elements : []
  check(Array.isArray(list), 'Use an ordered array of regions.')
  result.elements = list.map((item, i) => {
    const metaKeys = ['type', 'text', 'desc', 'palette', 'color_palette']
    const coords = ['x', 'y', 'width', 'height']
    let source = item,
      box
    if (pixels) {
      fields(item, [...coords, ...metaKeys, 'metadata'])
      if ('metadata' in item) {
        fields(item, [...coords, 'metadata'])
        fields(item.metadata, metaKeys)
        source = item.metadata
      }
      check(
        coords.every((key) => Number.isFinite(item[key])),
        'Missing pixel coordinates.'
      )
      const x = item.x / width,
        y = item.y / height
      box = [y, x, y + item.height / height, x + item.width / width].map((x) => x * 1000)
    } else {
      fields(item, [...metaKeys, 'bbox', 'crop', 'reference_index', 'remove', 'copy'])
      box = item.bbox
    }
    check(
      Array.isArray(box) && box.length === 4 && box.every(Number.isFinite),
      'Expected four coordinates in region ' + (i + 1)
    )
    const type = string(source, 'type', 'obj'),
      text = string(source, 'text')
    check(
      type === 'text' || (type === 'obj' && !text),
      'Choose type text for lettering or obj for objects.'
    )
    const edit = {}
    if ('crop' in item) {
      check(Array.isArray(item.crop) && item.crop.length === 4 && item.crop.every(Number.isFinite),
        'Expected four source coordinates.')
      edit.crop = sortedBox(...item.crop.map(roundGrid))
      const index = item.reference_index ?? 0
      check(Number.isInteger(index) && index >= 0 && index < 10, 'Invalid source picture.')
      edit.reference_index = index
      for (const key of ['remove', 'copy']) {
        if (!(key in item)) continue
        check(typeof item[key] === 'boolean', 'Invalid edit flag.')
        edit[key] = item[key]
      }
      check(!(edit.remove && edit.copy), 'Choose either copy or remove.')
    } else check(!('reference_index' in item || 'remove' in item || 'copy' in item), 'Missing source coordinates.')
    return {
      ...edit,
      type,
      text,
      desc: string(source, 'desc'),
      color_palette: colors(source, 5),
      bbox: sortedBox(...box.map(roundGrid)),
    }
  })
  return result
}
function encodeLayout(layout, includeSources = false, copyAll = false) {
  const { width, height, style, indent, elements } = layout
  const output = { width, height }
  for (const key of ['high_level_description', 'background']) if (layout[key]) output[key] = layout[key]
  if (style !== 'none') {
    output.style = style
    for (const key of [style, 'aesthetics', 'lighting', 'medium'])
      if (layout[key]) output[key] = layout[key]
    if (layout.color_palette.length) output.color_palette = layout.color_palette
  }
  if (indent !== 2) output.indent = indent
  output.elements = elements.map(({ type, text, desc, bbox, color_palette, crop, reference_index, remove, copy }) => {
    const region = { type, bbox, desc }
    if (includeSources && crop)
      Object.assign(region, { crop, reference_index: reference_index ?? 0, remove: !!remove, copy: !remove && (copy ?? copyAll) })
    if (type === 'text') region.text = text
    if (color_palette.length) region.color_palette = color_palette
    return region
  })
  return JSON.stringify(output, null, 2) + '\n'
}

export { readLayout, encodeLayout, clamp, roundGrid, sortedBox, sizeCheck }

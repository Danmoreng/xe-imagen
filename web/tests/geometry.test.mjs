import { test } from 'node:test'
import assert from 'node:assert/strict'
import { nearestSize, referenceBox, transform, pixels, drawBox, resolutionScale } from '../src/studio/geometry.js'
import { readLayout, encodeLayout, sizeCheck } from '../src/studio/schema.js'
import { captionLayout } from '../src/studio/composition.js'

test('drag in all directions, clamp, and preserve the original extent at edges', () => {
  const box = drawBox(900, 600, 100, 200)
  assert.deepEqual(box, [200, 100, 600, 900])
  assert.deepEqual(transform(box, -1000, 1000), [600, 0, 1000, 800])
  assert.deepEqual(transform(box, 1000, -1000, 'ne'), [0, 100, 600, 1000])
  assert.deepEqual(transform(box, 1000, 1000, 'nw'), [599, 899, 600, 900])
  assert.deepEqual(pixels(box, 1280, 720), [128, 144, 1024, 288])
})
test('convert legacy pixel boxes to Ideogram units once and round trip', () => {
  const value = readLayout({
    width: 1024,
    height: 512,
    boxes: [
      {
        x: 128,
        y: 64,
        width: 512,
        height: 256,
        metadata: { type: 'text', text: 'Hi', palette: ['aa33cc'] },
      },
    ],
  })
  assert.deepEqual(value.elements[0].bbox, [125, 125, 625, 625])
  assert.deepEqual(value.elements[0].color_palette, ['#AA33CC'])
  assert.deepEqual(readLayout(JSON.parse(encodeLayout(value))), value)
  assert.throws(() => readLayout({ elements: [{ bbox: [1, 2, 3] }] }))
  assert.throws(() => readLayout({ elements: [], boxes: [] }))
  assert.throws(() => sizeCheck(1000, 1000))
})

test('scale the canvas on the 16-pixel grid without ratio drift', () => {
  for (const [w, h] of [
    [1024, 1024],
    [832, 1248],
    [1280, 720],
    [720, 1280],
    [1344, 768],
    [992, 1312],
    [1536, 256],
    [4096, 4096],
    [8192, 2048],
    [2880, 576],
  ]) {
    const { x, y, min, max, value } = resolutionScale(w, h)
    assert.equal(x * value, w)
    assert.equal(y * value, h)
    for (let n = min; n <= max; n++) {
      sizeCheck(n * x, n * y)
      assert.equal(n * x * h, n * y * w)
    }
    assert.throws(() => sizeCheck(x * (max + 1), y * (max + 1)))
    assert.throws(() => sizeCheck(x * (min - 1), y * (min - 1)))
  }
  for (const [w, h] of [
    [0, 0],
    ['', 768],
    [1023, 768],
    [4112, 4096],
    [256, 1600],
  ])
    assert.equal(resolutionScale(w, h), null)
})

test('enhanced captions keep ordering, style, text, palettes and explicit bounds', () => {
  const raw = {
    high_level_description: 'A graphic poster',
    style_description: { art_style: 'linocut', medium: 'ink', color_palette: ['ccbbaa'] },
    compositional_deconstruction: {
      background: 'white paper',
      elements: [
        { type: 'text', text: 'FJORD', desc: 'Top center' },
        { type: 'obj', desc: 'A boat on the lower right', color_palette: ['#AA2233'] },
        { type: 'obj', desc: 'A fish', bbox: [520, 30, 820, 460] },
      ],
    },
  }
  const { layout, suggested } = captionLayout(raw, 1024, 768)
  assert.equal(suggested, 2)
  assert.equal(layout.art_style, 'linocut')
  assert.equal(layout.background, 'white paper')
  assert.equal(layout.elements[0].text, 'FJORD')
  assert(layout.elements[0].bbox[0] < layout.elements[1].bbox[0])
  assert(layout.elements[1].bbox[1] > 500)
  assert.deepEqual(layout.elements[2].bbox, [520, 30, 820, 460])
  assert.deepEqual(layout.elements[1].color_palette, ['#AA2233'])
  assert.deepEqual(readLayout(JSON.parse(encodeLayout(layout))), layout)
  assert(!('bbox' in raw.compositional_deconstruction.elements[0]))
  assert.throws(() => captionLayout({ unrecognized: true }, 1024, 768))
})

test('edit instructions retain requested changes, protected details and style', () => {
  const { layout, edit } = captionLayout(
    {
      instruction_caption: {
        high_level_instruction: 'Recolor',
        content_change_instructions: [{ type: 'object_reference:object_modify', desc: 'Blue sky' }],
        content_that_stay_the_same: [{ type: 'background_reference', desc: 'Trees' }],
        style_that_stay_the_same: [{ type: 'style_reference', desc: 'Photo' }],
      },
    },
    768,
    1024
  )
  assert(edit)
  assert.match(layout.background, /Keep .*Trees/)
  assert.match(layout.elements[0].desc, /Change .*Blue sky/)
  assert.match(layout.art_style, /Keep .*Photo/)
})

test('suggested boxes stay distinct for conflicting hints and follow paired placement', () => {
  const boxes = (descriptions, w = 1024, h = 1024) =>
    captionLayout(
      {
        compositional_deconstruction: {
          elements: descriptions.map((desc) => ({ type: 'obj', desc })),
        },
      },
      w,
      h
    ).layout.elements.map((e) => e.bbox)
  assert.deepEqual(boxes([]), [])
  const [left, right] = boxes(['Left', 'Right'], 720, 1280)
  assert(left[3] <= right[1])
  const [bottom, top] = boxes(['Bottom', 'Top'], 1280, 720)
  assert(top[2] <= bottom[0])
  const grid = boxes(['Center', 'Center', 'Center', 'Center'])
  for (const [i, [t, l, b, r]] of grid.entries())
    for (const [y, x, endY, endX] of grid.slice(i + 1))
      assert(b <= y || endY <= t || r <= x || endX <= l)
})

test('reference boxes account for centered letterboxing and ignore invalid detections', () => {
  const square = { width: 1024, height: 1024 }
  const wide = { width: 2048, height: 1024 }
  assert.deepEqual(referenceBox([100, 200, 900, 600], wide, square), [300, 200, 700, 600])
  assert.deepEqual(referenceBox([100, 200, 900, 600], square, wide), [100, 350, 900, 550])
  for (const box of [[0, 0, 1000, 1000], [20, 0, 20, 5], [-1, 0, 7, 9], [0, 0, 1]]) {
    assert.equal(referenceBox(box, wide, square), null)
  }
})

test('Match size returns the closest valid dimensions under grid, ratio, area and model limits', () => {
  for (const [w, h, limit, width, height] of [
    [1001, 753, 8192, 1008, 752],
    [1920, 1080, 8192, 1920, 1088],
    [736, 1136, 4096, 736, 1136],
    [10, 11, 4096, 256, 256],
    [5000, 800, 4096, 4096, 800],
    [5000, 800, 8192, 4992, 832],
    [5000, 3500, 8192, 4944, 3392],
    [8192, 8192, 8192, 4096, 4096],
  ]) {
    assert.deepEqual(nearestSize(w, h, limit), { width, height })
    assert.deepEqual(nearestSize(h, w, limit), { width: height, height: width })
    sizeCheck(width, height)
    assert.ok(resolutionScale(width, height, limit))
  }
})

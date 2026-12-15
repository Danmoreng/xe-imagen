// SPDX-License-Identifier: Apache-2.0
// Render both README figures from the same seven pairs of native and ComfyUI runs.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'

const file = name => new URL(name, import.meta.url)
const json = name => JSON.parse(readFileSync(file(name)))
const sha = name => createHash('sha256').update(readFileSync(file(name))).digest('hex')
const data = json('showcase-b70.json')
const jobs = json('showcase.json')
const models = { ideogram: 'Ideogram 4.6 Dev', flux3: 'FLUX.3 Image Klein' }
const scenes = {
  canal: 'Venice', radio: 'FM radio', cliffs: 'Faroe Islands', terraces: 'Rice terraces',
  forest: 'Forest fox', ferry: 'Ferry portrait', summit: 'Mountaineer'
}
const modes = { comfy: 'ComfyUI', quality: 'Quality', speed: 'Speed' }
const colors = { comfy: '#b5c3d1', quality: '#a5baff', speed: '#51e1c7' }
const rows = data.results
assert.equal(sha('showcase.json'), data.jobs_sha256)
assert.deepEqual(rows.map(r => [r.name, r.seed]), jobs.map(j => [j.name, j.seed]))
assert.deepEqual(jobs.map(j => j.name), Object.keys(scenes))
for (const model of Object.keys(models)) {
  const config = data.models[model]
  assert.equal(sha('../tools/imagegen/' + config.manifest), config.manifest_sha256)
  for (const row of rows) {
    for (const key of Object.keys(modes)) {
      const entry = row[model][key]
      assert(Number.isFinite(entry.seconds) && entry.seconds > 0)
      assert.match(entry.rgb_sha256, /^[0-9a-f]{64}$/)
      if (key !== 'comfy') assert(Number.isFinite(entry.ssim) && entry.ssim >= -1 && entry.ssim <= 1)
    }
  }
}
const mean = (model, key, field) => rows.reduce((a, r) => a + r[model][key][field], 0) / rows.length
const primary = '#f3f6fb', secondary = '#bbc9d8', faint = '#93a5b8'
const text = (x, y, value, size = 20, color = primary, weight = 400, anchor = 'start') =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}">${value}</text>`
const line = y => `<path d="M40 ${y}H1080" stroke="#304050"/>`
const bar = (x, y, width, height, color) =>
  `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="4" fill="${color}"/>`
function figure(name, height, title, description, body) {
  const svg = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="${height}" viewBox="0 0 1120 ${height}" role="img" aria-labelledby="title description">`,
    `<title id="title">${title}</title><desc id="description">${description}</desc>`,
    `<rect width="1120" height="${height}" fill="#101921" rx="18"/>`,
    '<g font-family="Inter,DejaVu Sans,sans-serif">',
    '<path fill="#51e1c7" d="M40 31h12v18H40zM55 31h12v6H55zM40 52h12v6H40zM55 40h12v18H55z"/>',
    text(80, 52, 'XE Imagen', 21, primary, 700),
    text(1080, 51, 'INTEL ARC PRO B70   /   1920 × 1280   /   1280 × 1920', 17, secondary, 500, 'end'),
    text(40, 109, title, 35, primary, 700),
    ...body, '</g></svg>', ''
  ].join('\n')
  writeFileSync(file('../docs/assets/' + name + '.svg'), svg)
}

function timeFigure(updated) {
  const times = [
    text(40, 145, 'Mean of seven scenes per model · One fresh process per image · Lower is faster', 20, secondary),
    line(171), text(40, 207, 'MODEL / MODE', 17, faint),
    text(328, 207, 'LOAD THROUGH PNG', 17, faint),
    text(905, 207, 'TIME SAVED', 17, faint, 500, 'end'),
    text(1080, 207, 'RGB SSIM', 17, faint, 500, 'end')
  ]
  const max = Math.max(...Object.keys(models).flatMap(m => Object.keys(modes).map(k => mean(m, k, 'seconds'))))
  for (const [i, [model, label]] of Object.entries(models).entries()) {
    const y = 247 + i * 206
    const baseline = mean(model, 'comfy', 'seconds')
    const steps = data.models[model].steps
    times.push(text(40, y, label, 23, primary, 700), text(328, y, steps + ' Euler steps', 18, secondary))
    for (const [j, [key, mode]] of Object.entries(modes).entries()) {
      const t = updated && key === 'speed' ? updated[model].seconds : mean(model, key, 'seconds')
      const ssim = updated && key === 'speed' ? updated[model].ssim : mean(model, key, 'ssim')
      const width = Math.round(t / max * 346)
      const color = colors[key], bottom = y + 44 + 44 * j
      times.push(text(60, bottom, mode, 20, color, 600), bar(328, bottom - 16, width, 16, color),
        text(688, bottom, t.toFixed(2) + ' s', 20),
        text(905, bottom, j ? ((1 - t / baseline) * 100).toFixed(1) + '%' : '—', 21, color, 700, 'end'),
        text(1080, bottom, j ? ssim.toFixed(4) : 'Reference', 20, color, 600, 'end'))
    }
    times.push(line(y + 160))
  }
  const note = updated
    ? 'Speed measured 15 Dec 2026 · Quality and ComfyUI measured 14 Dec 2026'
    : 'Time saved and mean SSIM use the ComfyUI results for the same model.'
  times.push(text(40, 649, note, 19, secondary))
  figure(updated ? 'speed-kernels-time' : 'showcase-time', 680, 'Time to generate one image',
    'Horizontal bars on a shared scale show mean elapsed seconds, including model loading, for ComfyUI and both XE Imagen profiles.', times)
}

timeFigure()

// Check the Speed baseline and the new outputs separately. The staged
// Ideogram run can change pixels even though the input noise is identical.
const previous = json('xmx-projections-b70.json')
const current = json('staged-qk-b70.json')
assert.equal(current.binary_sha256.control, previous.binary_sha256.control)
const speed = {}
for (const model of Object.keys(models)) {
  const cases = current.results.filter(r => r.model === model && !r.reference_rows)
  assert.equal(cases.length, jobs.length)
  for (const [i, r] of cases.entries()) {
    const original = rows[i]
    assert.equal(r.name, original.name)
    assert.equal(r.seed, original.seed)
    assert.equal(r.noise_sha256, original.noise_sha256)
    assert.equal(r.native_rgb_sha256, original[model].speed.rgb_sha256)
    assert.equal(r.comfy_rgb_sha256, original[model].comfy.rgb_sha256)
    assert.equal(r.previous_ssim, original[model].speed.ssim)
    assert.match(r.candidate_rgb_sha256, /^[0-9a-f]{64}$/)
    assert(r.native_ssim >= 0.95 && r.native_ssim <= 1)
    assert(r.comfy_ssim >= Math.min(0.95, r.previous_ssim) && r.comfy_ssim <= 1)
    if (model === 'flux3') {
      assert.equal(r.native_rgb_sha256, r.candidate_rgb_sha256)
      assert.equal(r.native_ssim, 1)
      assert.equal(r.comfy_ssim, r.previous_ssim)
    } else {
      assert.equal(r.staged_qk_steps, 8)
    }
    assert(Number.isFinite(r.candidate.seconds) && r.candidate.seconds > 0)
  }
  speed[model] = {
    seconds: cases.reduce((sum, r) => sum + r.candidate.seconds, 0) / cases.length,
    ssim: cases.reduce((sum, r) => sum + r.comfy_ssim, 0) / cases.length,
    cases
  }
}
timeFigure(speed)

function scoreFigure(updated) {
  const scores = [
    text(40, 145, 'Full-resolution RGB SSIM · Higher means closer to the same model in ComfyUI', 20, secondary), line(171),
    text(40, 246, 'SCENE', 17, faint)
  ]
  for (const [i, [model, label]] of Object.entries(models).entries()) {
    const start = 253 + 425 * i
    scores.push(text(start + 189, 209, label, 23, primary, 700, 'middle'))
    for (const [j, key] of ['quality', 'speed'].entries()) {
      const x = start + j * 205
      scores.push(text(x + 89, 246, modes[key], 20, colors[key], 600, 'middle'))
      for (const [k, row] of rows.entries()) {
        const y = 265 + 49 * k
        const value = updated && key === 'speed' ? updated[model].cases[k].comfy_ssim : row[model][key].ssim
        if (!i && !j) scores.push(text(40, y + 27, scenes[row.name], 20, secondary))
        scores.push(bar(x, y, 178, 39, '#1b2935'),
          bar(x, y, 5, 39, value >= 0.95 ? colors[key] : '#ffc581'),
          text(x + 89, y + 27, value.toFixed(4), 21, value >= 0.95 ? primary : '#ffc581', 600, 'middle'))
      }
    }
  }
  scores.push(line(617), text(40, 653, 'Amber marks scores below 0.95. SSIM measures structural similarity to the reference.', 19, secondary))
  figure(updated ? 'speed-kernels-ssim' : 'showcase-ssim', 684, 'Similarity by scene',
    'Quality and Speed are compared with their matching reference for each of the seven images.', scores)
}

scoreFigure()
scoreFigure(speed)

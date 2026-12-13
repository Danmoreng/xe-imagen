// SPDX-License-Identifier: Apache-2.0
// Rebuild the README chart from the published per-image measurements.
import { readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'

const file = name => new URL(name, import.meta.url)
const data = JSON.parse(readFileSync(file('b70.json')))
assert.equal(createHash('sha256').update(readFileSync(file('../tools/imagegen/ideogram46-int8.json'))).digest('hex'), data.manifest_sha256)
const input = readFileSync(file('jobs.json'))
assert.equal(createHash('sha256').update(input).digest('hex'), data.jobs_sha256)
const jobs = JSON.parse(input)
const rows = data.results
assert.equal(jobs[0].name, data.warmup.name)
assert.deepEqual(rows.map(r => [r.name, r.seed]), jobs.slice(1).map(r => [r.name, r.seed]))
const avg = key => rows.reduce((sum, r) => sum + r[key], 0) / rows.length
const baseline = avg('comfy_s')
const modes = [
  ['ComfyUI', 'comfy', '#a8bbd5'],
  ['Quality', 'quality', '#9cafff'],
  ['Speed', 'speed', '#49dcc6']
]

let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="526" viewBox="0 0 1120 526" role="img" aria-labelledby="title desc">
<title id="title">Ideogram 4.6 Dev on Intel Arc Pro B70</title>
<desc id="desc">Mean seconds through PNG and RGB SSIM relative to ComfyUI for eleven warm jobs. Each dot is one job.</desc>
<rect width="1120" height="526" fill="#10171e" rx="20"/>
<g font-family="Inter,DejaVu Sans,sans-serif" fill="#edf4f9">
<path fill="#49dcc6" d="M40 36h12v18H40zM55 36h12v6H55zM40 57h12v6H40zM55 45h12v18H55z"/>
<text x="81" y="58" font-size="21" font-weight="700">XE Imagen</text>
<text x="1078" y="58" text-anchor="end" fill="#abbecb" font-size="17">INTEL ARC PRO B70  /  INT8 CONVROT</text>
<text x="40" y="117" font-weight="700" font-size="36">Ideogram 4.6 Dev</text>
<text x="40" y="151" font-size="19" fill="#b5c5d3">${rows.length} warm renders · Same prompts, seeds and schedules · ${new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeZone: 'UTC' }).format(new Date(data.date))}</text>
<path d="M40 180H1080 M724 204V425 M40 448H1080" stroke="#32424c"/>
<g font-size="16" fill="#b5c5d3">
<text x="40" y="217">MODE</text>
<text x="173" y="217">MEAN TIME TO PNG</text>
<text x="685" y="217" text-anchor="end">TIME SAVED</text>
<text x="763" y="217">RGB SSIM</text>
<text x="1078" y="217" text-anchor="end">MEAN</text>
</g>`
for (const [i, [name, key, color]] of modes.entries()) {
  const y = 266 + i * 64
  const seconds = avg(key + '_s')
  const width = 300 * seconds / baseline
  const saved = (1 - seconds / baseline) * 100
  const mean = i ? avg(key + '_ssim') : 1
  svg += `
<text x="40" y="${y + 7}" font-size="22" font-weight="600">${name}</text>
<rect x="173" y="${y - 11}" width="${width}" height="22" rx="4" fill="${color}"/>
<text x="${185 + width}" y="${y + 7}" font-size="19">${seconds.toFixed(2)} s</text>
<text x="685" y="${y + 7}" text-anchor="end" fill="${color}" font-size="21" font-weight="700">${i ? saved.toFixed(1) + '%' : '—'}</text>
<text x="1078" y="${y + 7}" text-anchor="end" font-size="21" font-weight="600">${mean.toFixed(4)}</text>`
  if (i) {
    svg += `<path d="M765 ${y}h208" stroke="#526372"/>`
    for (const [j, r] of rows.entries()) {
      const score = r[key + '_ssim']
      assert(score >= 0.8 && score <= 1)
      svg += `<circle cx="${765 + (score - 0.8) * 1040}" cy="${y + (j % 3 - 1) * 6}" r="4.3" opacity=".8" fill="${color}"/>`
    }
  } else svg += '<text x="764" y="272" font-size="18" fill="#a8bbd5">Reference</text>'
}
svg += `
<g font-size="14" fill="#a5b6c4"><text x="756" y="430">0.8</text><text x="951" y="430">1.0</text></g>
<text x="40" y="481" fill="#c6d5de" font-size="17">Time saved uses the ComfyUI mean. Each dot represents one image.</text>
<text x="40" y="506" fill="#a5b6c4" font-size="16">SSIM measures structural similarity to the matching reference. It does not measure artistic quality.</text>
</g></svg>\n`
writeFileSync(file('../docs/assets/performance.svg'), svg)

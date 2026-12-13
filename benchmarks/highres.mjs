// SPDX-License-Identifier: Apache-2.0
// Validate matched high-resolution runs before comparing the saved PNGs.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'

const [metric, comfy, quality, speed] = process.argv.slice(2)
assert(speed, 'Usage: node benchmarks/highres.mjs build/ssim COMFY_DIR QUALITY_DIR SPEED_DIR')
const sha = data => createHash('sha256').update(data).digest('hex')
const file = name => readFileSync(new URL(name, import.meta.url))
const input = file('highres.json')
const jobs = JSON.parse(input)
const manifest = sha(file('../tools/imagegen/ideogram46-int8.json'))
function read(dir) {
  const report = JSON.parse(readFileSync(join(dir, 'report.json')))
  assert(report.complete)
  assert.equal(report.jobs_sha256, sha(input))
  assert.equal(report.manifest_sha256, manifest)
  assert.equal(report.results.length, jobs.length)
  return report
}
const ref = read(comfy)
const graph = JSON.parse(file('comfy-highres.json'))
const portrait = jobs.at(-1)
assert.equal(graph[2].inputs.text, portrait.prompt)
assert.equal(graph[6].inputs.noise_seed, portrait.seed)
for (const n of [5, 8]) {
  assert.equal(graph[n].inputs.width, portrait.width)
  assert.equal(graph[n].inputs.height, portrait.height)
}
assert.equal(graph[11].class_type, 'VAEDecodeTiled')
assert.equal(graph[11].inputs.tile_size, 1536)
assert.equal(graph[11].inputs.overlap, 128)
const native = { quality: read(quality), speed: read(speed) }
const rows = []
for (const [index, job] of jobs.entries()) {
  const base = ref.results[index]
  for (const [key, value] of Object.entries(job)) assert.deepEqual(base[key], value, key)
  assert.equal(base.denoiser_calls, 12)
  assert.equal(base.sampler, 'euler')
  assert.equal(base.scheduler, 'ideogram4')
  assert.equal(base.cfg, 1)
  assert.equal(base.denoise, 1)
  assert.ok(base.node_s[base.width === 4096 ? 'VAEDecodeTiled' : 'VAEDecode'] > 0)
  const png = join(comfy, base.png)
  assert.equal(sha(readFileSync(png)), base.png_sha256)
  const row = {
    name: base.name, width: base.width, height: base.height, seed: base.seed,
    noise_sha256: base.noise_sha256,
    comfy: {
      seconds: base.through_png_s, denoise_s: base.node_s.SamplerCustomAdvanced,
      decode_s: base.node_s.VAEDecodeTiled ?? base.node_s.VAEDecode,
      xpu_peak_bytes: base.peak_xpu_allocated, rgb_sha256: base.rgb_sha256
    }
  }
  for (const [mode, dir] of Object.entries({ quality, speed })) {
    assert.equal(native[mode].render_mode, mode)
    const result = native[mode].results[index]
    for (const key of ['name','prompt','width','height','seed','token_ids','noise_sha256',
      'sampler','scheduler','steps','cfg','denoise','denoiser_calls'])
      assert.deepEqual(result[key], base[key], key)
    for (const key of ['sigmas','eval_sigmas'])
      assert.deepEqual(result[key].map(Math.fround), base[key].map(Math.fround), key)
    assert.equal(result.in_loop_upload_bytes, 0)
    const scores = JSON.parse(execFileSync(metric, [png, join(dir, result.png), '--json']))
    assert.equal(scores.width, base.width)
    assert.equal(scores.height, base.height)
    assert.equal(scores.reference_rgb_sha256, base.rgb_sha256)
    assert.equal(scores.candidate_rgb_sha256, result.rgb_sha256)
    assert.equal(result.vae_tiles, base.width === 4096 ? 9 : 1)
    row[mode] = {
      seconds: result.through_png_s, denoise_s: result.denoise_ms/1000, decode_s: result.decode_ms/1000,
      ssim: scores.ssim, mae: scores.mae, vae_tiles: result.vae_tiles,
      peak_device_bytes: result.peak_device_bytes, encoder_cached_bytes: result.encoder_cached_bytes,
      rgb_sha256: result.rgb_sha256
    }
  }
  rows.push(row)
}
const { gpu, driver, model_revision, comfy_revision, jobs_sha256, manifest_sha256 } = ref
console.log(JSON.stringify({ gpu, driver, model_revision, comfy_revision, torch: ref.versions.torch,
  jobs_sha256, manifest_sha256, warmup: rows.shift(), results: rows }, null, 2))

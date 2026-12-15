// SPDX-License-Identifier: Apache-2.0
// Capture original PNGs from a local ComfyUI server, then compare offline.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'

const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const file = name => readFileSync(new URL(name, import.meta.url))
const suite = file('anima.json')
const jobs = JSON.parse(suite)
const baseline = JSON.parse(file('anima-inputs.json'))
const manifest = file('../tools/imagegen/anima-turbo.json')
const template = JSON.parse(file('anima-comfy-api.json'))
assert.equal(sha(suite), baseline.jobs_sha256)
assert.equal(baseline.comfy_revision, '35415aed11de69d5aee991790e29648e3dabfacd')

function graph(job) {
  const g = structuredClone(template)
  const input = id => g[id].inputs
  input(2).text = job.prompt
  input(5).width = job.width
  input(5).height = job.height
  input(6).noise_seed = job.seed
  input(7).sampler_name = job.sampler
  input(8).scheduler = job.scheduler
  input(8).steps = job.steps
  input(12).filename_prefix = 'anima-' + job.name
  return g
}

// The CPU reference uses little-endian 32-bit integer IDs and float32
// weights, sigmas and latent noise from the pinned ComfyUI checkout.
function checkInputs(row, job) {
  for (const [key, value] of Object.entries(job)) assert.deepEqual(row[key], value, job.name + ' ' + key)
  const ref = baseline.scenes[job.name]
  assert.equal(row.noise_sha256, ref.noise_sha256, job.name + ' noise')
  const expected = { token_ids: ref.qwen_ids_sha256, t5_token_ids: ref.t5_ids_sha256,
    t5_weights: ref.t5_weights_sha256, sigmas: ref.sigmas_sha256 }
  for (const [key, hash] of Object.entries(expected)) {
    const bytes = Buffer.alloc(row[key].length * 4)
    row[key].forEach((value, i) => {
      if (key.endsWith('_ids')) bytes.writeInt32LE(value, 4*i)
      else bytes.writeFloatLE(value, 4*i)
    })
    assert.equal(sha(bytes), hash, job.name + ' ' + key)
  }
  assert.equal(row.denoise, 1)
  assert.equal(row.init, null)
  assert.deepEqual(row.reference, [])
}

async function capture(dir, port = '8188') {
  assert(/^\d{1,5}$/.test(port) && +port > 0 && +port <= 65535)
  const base = 'http://127.0.0.1:' + port
  async function request(path, body) {
    const response = await fetch(base + path, {
      redirect: 'error', signal: AbortSignal.timeout(30000),
      ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
    })
    if (!response.ok) throw Error(path + ' ' + response.status + ' ' + (await response.text()).slice(0, 512))
    return response
  }
  const queue = await (await request('/queue')).json()
  assert(!queue.queue_running.length && !queue.queue_pending.length, 'Start with an idle ComfyUI server')
  mkdirSync(dir)
  for (const job of jobs) {
    const prompt = graph(job)
    const { prompt_id: id } = await (await request('/prompt', { prompt })).json()
    assert.match(id, /^[0-9a-f-]{36}$/)
    console.error(job.name, id)
    const deadline = Date.now() + 300000
    let history
    do {
      assert(Date.now() < deadline, 'Check the existing ComfyUI job ' + id + ' before retrying')
      await delay(250)
      history = (await (await request('/history/' + id)).json())[id]
    } while (!history)
    assert.equal(history.status.status_str, 'success', 'ComfyUI failed for ' + id)
    assert.deepEqual(history.prompt[2], prompt)
    const images = history.outputs[12].images
    assert.equal(images.length, 1)
    const [{ filename, subfolder, type }] = images
    assert.equal(type, 'output')
    const response = await request('/view?' + new URLSearchParams({ filename, subfolder, type }))
    const png = Buffer.from(await response.arrayBuffer())
    assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a')
    const stem = join(dir, job.name)
    writeFileSync(stem + '.png', png, { flag: 'wx' })
    writeFileSync(stem + '.json', JSON.stringify({ id, prompt, sha256: sha(png) }, null, 2), { flag: 'wx' })
  }
}

// Check both reference captures before reporting a deterministic score.
// A matching graph alone cannot establish that the pixels were reproduced.
function verify(metric, ref, repeat, native) {
  const a = compare(metric, ref, native)
  const b = compare(metric, repeat, native)
  const record = JSON.parse(file('anima-b70.json'))
  for (const [i, row] of a.entries()) {
    assert.equal(row.reference_rgb_sha256, b[i].reference_rgb_sha256,
      row.name + ' reference changed between ComfyUI runs')
    assert.equal(row.reference_rgb_sha256, record.scenes[i].comfy_rgb_sha256[0],
      row.name + ' differs from the pinned B70 capture. Use compare for other environments.')
  }
  return { scenes: a, mean_rgb_ssim: a.reduce((s, row) => s + row.ssim, 0) / a.length }
}

function compare(metric, ref, native) {
  const report = JSON.parse(readFileSync(join(native, 'report.json')))
  assert.equal(report.complete, true)
  assert.equal(report.model, 'anima')
  assert.equal(report.jobs_sha256, baseline.jobs_sha256)
  assert.equal(report.manifest_sha256, sha(manifest))
  assert.equal(report.results.length, jobs.length)
  return jobs.map((job, i) => {
    const row = report.results[i]
    checkInputs(row, job)
    assert.equal(row.denoiser_calls, job.steps)
    assert.equal(row.transformer_blocks, job.steps * 28)
    assert.equal(row.precision, 'bf16')
    assert.equal(row.png, i + '-' + job.name + '.png')
    const stem = join(ref, job.name)
    const source = JSON.parse(readFileSync(stem + '.json'))
    assert.deepEqual(source.prompt, graph(job))
    assert.equal(sha(readFileSync(stem + '.png')), source.sha256)
    const result = JSON.parse(execFileSync(metric, [stem + '.png', join(native, row.png), '--json']))
    assert.equal(result.width, job.width)
    assert.equal(result.height, job.height)
    assert.equal(result.candidate_rgb_sha256, row.rgb_sha256)
    return { name: job.name, steps: job.steps, seed: job.seed, ...result }
  })
}

const [command, ...args] = process.argv.slice(2)
if (command === 'capture' && args.length >= 1 && args.length <= 2) await capture(...args)
else if (command === 'compare' && args.length === 3) console.log(JSON.stringify(compare(...args), null, 2))
else if (command === 'verify' && args.length === 4) console.log(JSON.stringify(verify(...args), null, 2))
else if (command === 'inspect' && args.length === 2) {
  const [binary, manifestPath] = args
  const lines = execFileSync(binary, ['inspect', manifestPath, '--jobs', fileURLToPath(new URL('anima.json', import.meta.url))],
    { encoding: 'utf8' }).trim().split('\n')
  assert.equal(lines.length, jobs.length)
  jobs.forEach((job, index) => checkInputs(JSON.parse(lines[index]), job))
  console.log('All three scenes match the ComfyUI input digests.')
} else throw Error('Use capture NEW_DIR [PORT], inspect BINARY MANIFEST compare SSIM COMFY_DIR NATIVE_DIR or verify SSIM REF1 REF2 NATIVE_DIR')

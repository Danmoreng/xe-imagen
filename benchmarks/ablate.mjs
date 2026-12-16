// SPDX-License-Identifier: Apache-2.0
// Generate matched inputs and validate the actual dispatch counters. Run
// perceptual.mjs separately so CPU scoring cannot affect render timings.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const [binary, manifest, dir] = process.argv.slice(2)
assert(dir, 'node benchmarks/ablate.mjs BINARY IDEOGRAM_MANIFEST NEW_DIRECTORY')
const read = file => JSON.parse(readFileSync(join(dir, file)))
const save = (file, value) => writeFileSync(join(dir, file), JSON.stringify(value, null, 2)+'\n', {flag:'wx'})
execFileSync(process.execPath, [fileURLToPath(new URL('holdout.mjs', import.meta.url)), dir])
const {text, edits} = JSON.parse(readFileSync(new URL('holdout.json', import.meta.url)))
const schedules = [6, 8, 10, 12, 16, 'custom']
const sigmas = [1, .95, .84, .751, .75, .6, .48, .3, .15, .05, 0]
const anima = schedules.flatMap(key => read('anima.json').map(job => ({
  ...job, name:job.name+'-'+key,
  ...(key === 'custom' ? {scheduler:key, steps:sigmas.length-1, sigmas} : {steps:key})
})))
const flux = read('flux3.json').slice(text.length)
assert.equal(flux.length, edits.length)
for (const [model, jobs] of [['anima', anima], ['flux3', flux]]) {
  // Put a distinct prompt ahead of the first measurement.
  save(model+'-matrix.json', [{...jobs.at(-1),name:'warmup'}, ...jobs])
}
function run(name, model, mode, flags=[]) {
  const input = join(dir, model+'-matrix.json')
  console.log(new Date().toISOString(), name)
  execFileSync(binary, ['generate', manifest, '@embedded', join(dir,name), ...flags,
    '--jobs', input, '--mode', mode], {stdio:['ignore','ignore','inherit']})
  const report = read(name+'/report.json')
  const jobs = read(model+'-matrix.json')
  assert(report.complete && report.results.length === jobs.length)
  for (const [i,row] of report.results.entries()) {
    assert.equal(row.profile, mode)
    assert.equal(row.name, jobs[i].name)
    assert.equal(row.seed, jobs[i].seed)
    assert.equal(row.prompt, jobs[i].prompt)
    assert.equal(row.precision, row.int8_steps ? 'bf16+int8' : 'bf16')
    assert.equal(row.full_network, !row.skipped_blocks)
    assert.equal(row.approximations.includes('w8a8'), row.int8_steps > 0)
    if (mode === 'quality') assert.deepEqual(row.approximations, [])
    if (model === 'anima') {
      const validated = row.scheduler === 'simple' && row.steps >= 8 && row.steps <= 12
      const mixed = mode === 'speed' && (validated || flags.includes('trial'))
      const predict = validated && mode === 'speed' && !flags.includes('--no-block-skip')
      assert.equal(row.int8_steps, mixed ? row.sigmas.slice(0,-1).filter(s=>s<=.75).length : 0)
      assert.equal(row.predicted_blocks, predict ? 3 : 0)
      assert.equal(row.transformer_blocks + row.skipped_blocks, 28*row.denoiser_calls)
    } else {
      assert(row.reference_cache_hits && row.int8_attention_blocks)
      assert.equal(row.approximations.includes('tile_skip'), !flags.includes('--no-tile-skip'))
      assert.equal(row.transformer_blocks + row.skipped_blocks, 43*row.denoiser_calls)
    }
  }
  return report.results.slice(1)
}
const pairs = [], rows = []
function compare(left, a, right, b) {
  for (const [i, x] of a.entries()) {
    const y = b[i]
    for (const key of ['name','noise_sha256','prompt','seed','width','height','sampler','sigmas'])
      assert.deepEqual(x[key], y[key], key)
    const name = left+'_'+right+'_'+x.name
    const ocr = text.find(t=>t.seed===x.seed)?.ocr
    pairs.push({name, ocr, reference:left+'/'+x.png, candidate:right+'/'+y.png})
    const stats = r=>({seconds:r.through_png_s, denoise_ms:r.denoise_ms, int8_steps:r.int8_steps,
      skipped_blocks:r.skipped_blocks, approximations:r.approximations})
    rows.push({name, reference:stats(x), candidate:stats(y), identical:x.rgb_sha256===y.rgb_sha256})
  }
}
const quality = run('quality','anima','quality')
const speed = run('speed','anima','speed',['--anima-int8','original'])
const mixed = run('int8','anima','speed',['--no-block-skip','--anima-int8','trial'])
compare('quality',quality,'speed',speed)
compare('quality',quality,'int8',mixed)
const dense = run('dense','flux3','speed',['--no-tile-skip'])
const selective = run('selective','flux3','speed')
compare('dense',dense,'selective',selective)
save('pairs.json', pairs)
save('timings.json', rows)

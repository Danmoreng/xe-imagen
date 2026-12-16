// SPDX-License-Identifier: Apache-2.0
// GPU integration. The stock manifests and the embedded kernels are required.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const [binary, manifest, dir] = process.argv.slice(2)
assert(dir, 'node tests/speed_controls.mjs BINARY IDEOGRAM_MANIFEST NEW_DIRECTORY')
execFileSync(process.execPath,[fileURLToPath(new URL('../benchmarks/holdout.mjs',import.meta.url)), dir])
let index = 0
function run(job, flags=[], count=0) {
  const name = 'case-'+(++index)
  const path = join(dir,name+'.json')
  writeFileSync(path,JSON.stringify([{width:512,height:512,prompt:'A glass vase',seed:123,...job}]))
  const output = join(dir,name)
  const args = count ? ['bench-sampling', manifest, '@embedded', String(count)] :
    ['generate', manifest, '@embedded', output]
  const stdout = execFileSync(binary, [...args,...flags,'--jobs',path,'--mode','speed'])
  // Level Zero emits device diagnostics before the sampling JSON line.
  const lines = stdout.toString().split('\n').filter(line=>line.startsWith('{'))
  if (count) assert.equal(lines.length, 1)
  const row = count ? JSON.parse(lines[0]) : JSON.parse(readFileSync(join(output,'report.json'))).results[0]
  assert.equal(row.profile,'speed')
  assert.equal(row.precision,row.int8_steps?'bf16+int8':'bf16')
  assert.equal(row.full_network,!row.skipped_blocks)
  return row
}
const base = {model:'anima',steps:8}
const full = run(base,['--no-block-skip'])
assert.deepEqual(full.approximations,['w8a8'])
assert.equal(full.int8_steps,4)
assert.equal(full.predicted_blocks,0)
for (const steps of [6,16]) {
  const validated = run({...base,steps})
  assert.equal(validated.int8_steps,steps/2)
  assert.equal(validated.full_network,true)
  const original = run({...base,steps},['--anima-int8','original'])
  assert.deepEqual(original.approximations,[])
}
const predicted = run(base,['--anima-int8','off'])
assert.deepEqual(predicted.approximations,['residual_prediction'])
assert.equal(predicted.precision,'bf16')
const early = run(base,[],2)
assert.equal(early.precision,'bf16')
assert.deepEqual(early.approximations,[])
const cached = {model:'ideogram',steps:4,reuse_steps:[2]}
const reused = run(cached)
assert.equal(reused.skipped_blocks,32)
assert(reused.approximations.includes('residual_reuse'))
const complete = run(cached,['--no-block-skip'])
assert.equal(complete.transformer_blocks,4*34)
assert(!complete.approximations.includes('residual_reuse'))
const edit = {model:'flux3',steps:8,reference:['sunset.png']}
const direct = run(edit,['--no-ref-cache'])
assert.equal(direct.reference_cache_hits,0)
assert.equal(direct.skipped_blocks,0)
assert(direct.approximations.includes('tile_skip'))
const dense = run(edit,['--no-tile-skip'])
assert(dense.reference_cache_hits>0)
assert(!dense.approximations.includes('tile_skip'))
assert.equal(run(edit,['--no-block-skip']).rgb_sha256,direct.rgb_sha256)
console.log('PASS profile reporting, sampling probe and independent Speed controls')

// SPDX-License-Identifier: Apache-2.0
// Usage: node benchmarks/anima_gemm_summary.mjs RUN_DIRECTORY
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const load = name => JSON.parse(readFileSync(join(process.argv[2],name+'.json')))
const {sha256, runs} = load('runs')
const scores = load('scores')
const baseline = JSON.parse(readFileSync(new URL('../tests/fixtures/b70.json',import.meta.url))).cases[0]
const median = xs => {
  const values = [...xs].sort((a,b)=>a-b)
  return (values[Math.floor(xs.length/2)] + values[Math.floor((xs.length-1)/2)])/2
}
const mean = xs => xs.reduce((a,b)=>a+b)/xs.length
const timing = {}
assert.equal(runs.length,20)
assert.equal(scores.length,42)
for (const mode of ['quality','speed']) {
  const sample = path => runs.filter(x=>x.mode===mode && x.path===path).sort((a,b)=>a.round-b.round)
  const split = sample('split'), uniform = sample('uniform')
  for (const arm of [split,uniform]) {
    assert.deepEqual(arm.map(x=>x.round),[0,1,2,3,4])
    for (const {rows} of arm) {
      assert.equal(rows.length,22)
      assert.deepEqual(rows.map(x=>x.rgb_sha256),arm[0].rows.map(x=>x.rgb_sha256))
    }
  }
  assert.equal(split[0].rows.find(r=>r.name===baseline.job.name).rgb_sha256,baseline.profiles[mode].rgb_sha256)
  timing[mode] = {}
  for (const [label,measure] of Object.entries({
    cold_s: rows => rows[0].through_png_s,
    warm_s: rows => mean(rows.slice(1).map(x=>x.through_png_s)),
    warm_denoise_ms: rows => mean(rows.slice(1).map(x=>x.denoise_ms))
  })) {
    const [a,b] = [split,uniform].map(arm=>arm.map(x=>measure(x.rows)))
    const paired = b.map((x,i)=>100*(x/a[i]-1))
    timing[mode][label] = {split:a,uniform:b,split_median:median(a),uniform_median:median(b),
      paired_delta_pct:paired,median_delta_pct:median(paired)}
  }
}
console.log(JSON.stringify({comparison_commit:'229496d',sha256,timing,scores},
    (_,v)=>typeof v==='number'?Number(v.toFixed(7)):v,2))

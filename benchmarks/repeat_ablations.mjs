// SPDX-License-Identifier: Apache-2.0
// Hold scene, seed, resolution and schedule constant to measure warm timing noise.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join } from 'node:path'

const [binary, manifest, dir] = process.argv.slice(2)
assert(dir, 'node benchmarks/repeat_ablations.mjs BINARY IDEOGRAM_MANIFEST NEW_DIRECTORY')
mkdirSync(dir)
const {job} = JSON.parse(readFileSync(new URL('../tests/fixtures/b70.json', import.meta.url))).cases[0]
assert.equal(job.model, 'anima')
const rows = []
for (const key of [6, 8, 10, 12, 16, 'custom']) {
  const schedule = key === 'custom' ?
    {scheduler:key, steps:10, sigmas:[1,.95,.84,.751,.75,.6,.48,.3,.15,.05,0]} : {steps:key}
  for (let i=0;i<6;i++) rows.push({...job,...schedule, name:'fixed-'+key+'-'+i})
}
const path = join(dir,'fixed.json')
writeFileSync(path,JSON.stringify(rows))
const result = {}
for (const [label,flags] of [['speed',['--anima-int8','original']],['int8',['--no-block-skip','--anima-int8','trial']]]) {
  execFileSync(binary, ['generate', manifest, '@embedded', join(dir,label), ...flags,
    '--jobs', path, '--mode','speed'], {stdio:['ignore','ignore','inherit']})
  const report = JSON.parse(readFileSync(join(dir,label,'report.json')))
  assert(report.complete && report.results.length === rows.length)
  for (let i=0;i<rows.length;i+=6) {
    const group = report.results.slice(i,i+6)
    const head = group[0]
    const key = head.scheduler==='custom'?'custom':head.steps
    for (const [j,r] of group.entries()) {
      assert.equal(r.name, rows[i+j].name)
      assert.equal(r.rgb_sha256, head.rgb_sha256)
      assert.equal(r.seed,job.seed)
      assert.equal(r.profile,'speed')
      if (j) assert(r.conditioning_reused)
      if (label==='int8') assert(r.int8_steps > 0 && r.full_network)
    }
    const seconds = group.slice(1).map(r=>r.through_png_s)
    const median = xs => [...xs].sort((a,b)=>a-b)[2]
    const med = median(seconds)
    result[key] ??= {}
    result[key][label] = {seconds, median_s:med, mad_s:median(seconds.map(s=>Math.abs(s-med))),
      int8_steps:head.int8_steps, skipped_blocks:head.skipped_blocks, rgb_sha256:head.rgb_sha256}
  }
}
writeFileSync(join(dir,'result.json'), JSON.stringify(result,null,2)+'\n')

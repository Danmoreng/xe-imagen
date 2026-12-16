// SPDX-License-Identifier: Apache-2.0
// Summarize the warm matched jobs from ablate.mjs after perceptual scoring.
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const [dir, output] = process.argv.slice(2)
assert(output, 'node benchmarks/ablation_summary.mjs MATRIX NEW_RESULT.json')
const read = name => JSON.parse(readFileSync(join(dir,name+'.json')))
const timings = read('timings')
const scores = read('scores')
assert.equal(timings.length, 125)
assert.equal(scores.length, timings.length)
const groups = new Map()
const scenes = timings.map(({name,reference,candidate,identical},i) => {
  const score = scores[i]
  assert.equal(score.name, name)
  assert.equal(identical, score.reference_rgb_sha256 === score.candidate_rgb_sha256)
  const [a,b,scene] = name.split('_')
  const key = a+'-'+b+(a==='quality' ? '-'+scene.split('-').at(-1) : '')
  if (!groups.has(key)) groups.set(key, [])
  const {ssim,ms_ssim,lpips_squeeze,reference_cer,candidate_cer} = score
  const row = {name, identical, reference_s:reference.seconds, candidate_s:candidate.seconds,
    int8_steps:candidate.int8_steps, skipped_blocks:candidate.skipped_blocks,
    ssim, ms_ssim, lpips_squeeze, reference_cer, candidate_cer}
  groups.get(key).push(row)
  return row
})
const median = xs => {
  const a = [...xs].sort((a,b)=>a-b)
  return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2
}
const round = x => Number(x.toFixed(6))
function summarize(rows) {
  assert(rows.length >= 5)
  const column = key => rows.map(row=>row[key])
  const ratios = rows.map(r=>r.reference_s/r.candidate_s)
  const speedup = median(ratios)
  const worst = (metric, sign) => rows.reduce((a,b)=>sign*a[metric]>sign*b[metric]?a:b)
  return {
    n:rows.length, identical:rows.filter(r=>r.identical).length,
    reference_s:round(median(column('reference_s'))), candidate_s:round(median(column('candidate_s'))),
    paired_speedup:round(speedup), ratio_mad:round(median(ratios.map(x=>Math.abs(x-speedup)))),
    min_ssim:round(Math.min(...column('ssim'))), min_ms_ssim:round(Math.min(...column('ms_ssim'))),
    max_lpips:round(Math.max(...column('lpips_squeeze'))),
    lowest_ssim:worst('ssim',-1).name, highest_lpips:worst('lpips_squeeze',1).name
  }
}
assert.equal(groups.size, 13)
const summary = Object.fromEntries([...groups].map(([key,rows])=>[key,summarize(rows)]))
writeFileSync(output,JSON.stringify({summary,scenes},null,2)+'\n',{flag:'wx'})

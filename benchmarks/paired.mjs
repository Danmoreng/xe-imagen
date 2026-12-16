// SPDX-License-Identifier: Apache-2.0
// Assemble one revision's raw records and chart from run_comfy.mjs output.
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { stats } from './run_comfy.mjs'

const [root,output] = process.argv.slice(2)
assert(output,'node benchmarks/paired.mjs RUN_ROOT OUTPUT_PREFIX')
const rows=[], pairs=[]
const models = ['anima','flux3','ideogram']
const runs = ['default','quality','speed','deterministic']
for (const model of models) {
  const group = runs.map(run=>{
    const dir = join(root,model+'-'+run)
    const row = JSON.parse(readFileSync(join(dir,'result.json')))
    assert.equal(row.run,run)
    assert.equal(row.model,model)
    assert(row.samples[0].warmup && row.samples.slice(1).every(s=>!s.warmup))
    assert.deepEqual(row.stats,stats(row.samples.slice(1).map(s=>s.through_png_s)))
    rows.push(row)
    return row
  })
  for (const row of group) {
    for (const key of ['manifest_sha256','job','files'])
      assert.deepEqual(row[key],group[0][key])
    assert.deepEqual(row.samples.map(s=>s.seed),group[0].samples.map(s=>s.seed))
  }
  assert.equal(group[0].graph_sha256,group[3].graph_sha256)
  for (const row of group.slice(1,3)) for (const [i,s] of row.samples.entries()) {
    if (i===0) continue
    assert.equal(s.noise_sha256,group[1].samples[i].noise_sha256)
    pairs.push({name:model+'-'+row.run+'-'+s.seed,
      reference:join(model+'-deterministic','output',group[3].samples[i].png),
      candidate:join(model+'-'+row.run,'native',s.png)})
  }
}
const {width,height}=rows[0].job
assert(rows.every(r=>r.job.width===width && r.job.height===height))
assert.equal(new Set(rows.map(r=>r.workload)).size,1)
for (const key of ['date','commit','page_cache','harness_sha256','binary_sha256','comfy_commit','torch','device'])
  assert.equal(new Set(rows.filter(r=>key in r).map(r=>JSON.stringify(r[key]))).size,1,key)
writeFileSync(join(root,'pairs.json'),JSON.stringify(pairs,null,2)+'\n')
writeFileSync(output+'.json',JSON.stringify(rows,null,2)+'\n')
const shown = rows.filter(r=>r.run!=='deterministic')
const scale=470/Math.max(...shown.map(r=>r.stats.max))
const colors={quality:'#6051bd',speed:'#137d69',default:'#59758e'}
let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="960" height="510" viewBox="0 0 960 510">
<rect width="100%" height="100%" fill="#f7f9fc"/>
<g font-family="sans-serif" fill="#192e45">
<text x="26" y="34" font-weight="bold" font-size="21">Arc Pro B70 · warm seconds to PNG</text>
<text x="26" y="60" font-size="14">Median and interquartile range · ${rows[0].stats.n} measured images per bar · lower is faster</text>
`
for (const [i,{model,run,stats:s}] of shown.entries()) {
  const y=95+41*i+12*Math.floor(i/3)
  svg+=`<text x="26" y="${y+5}" font-size="15">${model} · ${run==='default'?'ComfyUI':run}</text>
<rect x="202" y="${y-10}" width="${s.median*scale}" height="20" fill="${colors[run]}"/>
<path d="M${202+s.p25*scale} ${y-6}v12m0 -6H${202+s.p75*scale}m0 -6v12" fill="none" stroke="#14202c" stroke-width="2"/>
<text x="690" y="${y+5}" font-size="14">${s.median.toFixed(3)} s [${s.p25.toFixed(3)}, ${s.p75.toFixed(3)}]</text>
`
}
svg+=`<text x="26" y="488" font-size="13">${rows[0].date} · ${rows[0].commit.slice(0,12)} · ${width} × ${height} · ComfyUI default · PNG level 4</text></g></svg>\n`
writeFileSync(output+'.svg',svg)

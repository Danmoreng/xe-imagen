// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict'
import { readFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { energyMonitor } from '../benchmarks/drm.mjs'
import { graph, stats } from '../benchmarks/run_comfy.mjs'
const read = file=>JSON.parse(readFileSync(new URL(file,import.meta.url)))
assert.deepEqual(stats([4,1,2,5,3]),{n:5,min:1,p25:2,median:3,p75:4,max:5,iqr:2})
assert.equal(stats([1,2,3,4,5,6]).p25,2.25)
assert.throws(()=>stats([1,2,3,4]))
assert.throws(()=>stats([1,2,3,4,NaN]))
for (const {job} of read('fixtures/b70.json').cases) {
  const g=graph(job)
  assert.equal(g[2].inputs.text,job.prompt)
  assert.equal(g[5].inputs.width,job.width)
  assert.equal(g[6].inputs.noise_seed,job.seed)
  assert.equal(g[8].inputs.steps,job.steps)
  assert.equal(g[13],undefined)
  assert.deepEqual(graph(job,true)[4].inputs.model,['13',0])
}
const {text,edits}=read('../benchmarks/holdout.json')
assert(text.length>=10 && edits.length>=5)
assert.equal(new Set([...text,...edits].map(j=>j.seed)).size,text.length+edits.length)
assert(text.some(j=>j.ocr && j.prompt.includes(j.ocr)))

const root=mkdtempSync(join(tmpdir(),'xe-drm-'))
try {
  mkdirSync(join(root,'card0','device'),{recursive:true})
  const device='[0] Intel | pci=0x1234 | support=experimental (test)'
  function add(name) {
    const dir=join(root,name,'device')
    const hw=join(dir,'hwmon','hwmon1')
    mkdirSync(hw,{recursive:true})
    writeFileSync(join(dir,'vendor'),'0x8086')
    writeFileSync(join(dir,'device'),'0x1234')
    writeFileSync(join(hw,'energy2_label'),'card')
    return join(hw,'energy2_input')
  }
  const counter=add('card1')
  assert.equal(energyMonitor(device,root),counter)
  add('card2')
  assert.throws(()=>energyMonitor(device,root),/one DRM card/)
} finally {
  rmSync(root,{recursive:true,force:true})
}

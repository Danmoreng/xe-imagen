// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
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

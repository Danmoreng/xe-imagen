// SPDX-License-Identifier: Apache-2.0
// Write a pair list beside the two native runs for perceptual.mjs.
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'

const [model,reference,candidate,output] = process.argv.slice(2)
assert(output,'expected MODEL REFERENCE_DIR CANDIDATE_DIR PAIRS.json')
assert(['anima','ideogram','flux3'].includes(model))
const read=path=>JSON.parse(readFileSync(path))
const {text,edits}=read(new URL('holdout.json',import.meta.url))
const jobs=model==='flux3'?[...text,...edits]:text
const reports=[reference,candidate].map(dir=>read(join(dir,'report.json')))
for (const report of reports) assert(report.complete && report.results.length===jobs.length)
const pairs=jobs.map(({name,prompt,seed,ocr},i)=>{
  const [a,b]=reports.map(r=>r.results[i])
  for (const row of [a,b]) {
    assert.equal(row.model,model)
    assert.equal(row.name,name)
    assert.equal(row.seed,seed)
    assert.equal(row.prompt,prompt)
    assert(row.width===1024 && row.height===1024)
  }
  assert.equal(a.noise_sha256,b.noise_sha256)
  const path=(dir,png)=>relative(dirname(resolve(output)),resolve(dir,png))
  return {name,ocr,reference:path(reference,a.png),candidate:path(candidate,b.png)}
})
writeFileSync(output,JSON.stringify(pairs,null,2)+'\n',{flag:'wx'})

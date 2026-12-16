// SPDX-License-Identifier: Apache-2.0
// Supplemental edit stress test. Keep the primary holdout unchanged.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const [binary, manifest, dir] = process.argv.slice(2)
assert(dir, 'node benchmarks/late_caption.mjs BINARY IDEOGRAM_MANIFEST NEW_DIRECTORY')
const read = file => JSON.parse(readFileSync(join(dir,file)))
const save = (file,value) => writeFileSync(join(dir,file),JSON.stringify(value,null,2)+'\n',{flag:'wx'})
execFileSync(process.execPath,[fileURLToPath(new URL('holdout.mjs',import.meta.url)), dir])
const prefix = 'This is an illustration in a series of square graphic designs. Preserve the proportions, viewpoint, arrangement, edge quality, flat shapes and simple style of the original artwork. The final image should stay within the same frame and should still belong to the same set. Avoid adding any text, captions, labels, frames or decorative borders. Make just the local change described at the end of this instruction. Leave the other features as they are. Here is the requested change. '
const edits = read('flux3.json').filter(job=>job.reference)
assert.equal(edits.length,5)
const jobs = [{...edits.at(-1),name:'warmup'},...edits].map(job=>({...job,prompt:prefix+job.prompt}))
save('late.json', jobs)
const input = join(dir,'late.json')
const inspect = execFileSync(binary, ['inspect',manifest,'--jobs',input],{encoding:'utf8'})
const tokens = inspect.trim().split('\n').map(line=>JSON.parse(line).token_ids)
const lengths = tokens.map(ids=>ids.filter(id=>id!==151643).length)
assert(lengths.every(n=>n>96))
if (process.argv.includes('--inspect')) {
  console.log(lengths)
  process.exit(0)
}
const [dense,selective] = ['dense','selective'].map(label=>{
  const flags=label==='dense'?['--no-tile-skip']:[]
  execFileSync(binary,['generate',manifest,'@embedded',join(dir,label),...flags,'--jobs',input,'--mode','speed'],
    {stdio:['ignore','ignore','inherit']})
  const report=read(label+'/report.json')
  assert(report.complete && report.results.length===jobs.length)
  for(const [i,row] of report.results.entries()) {
    assert.equal(row.prompt,jobs[i].prompt)
    assert.deepEqual(row.token_ids,tokens[i])
    assert.equal(row.approximations.includes('tile_skip'),label==='selective')
    assert(row.reference_cache_hits>0)
  }
  return report.results
})
save('timings.json',jobs.slice(1).map(({name},i)=>{
  const a=dense[i+1], b=selective[i+1]
  assert.equal(a.noise_sha256,b.noise_sha256)
  assert.equal(a.skipped_blocks,b.skipped_blocks)
  return {name,tokens:lengths[i+1],dense_s:a.through_png_s,selective_s:b.through_png_s}
}))
save('pairs.json',jobs.slice(1).map(({name},i)=>({
  name,reference:'dense/'+dense[i+1].png,candidate:'selective/'+selective[i+1].png
})))

// SPDX-License-Identifier: Apache-2.0
// Diagnostic replay of the archived binaries, not a current performance claim.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from 'node:fs'
import { join, resolve, dirname } from 'node:path'
import { stats } from './run_comfy.mjs'

const [staged,shared,manifest,image,out]=process.argv.slice(2).map(p=>resolve(p))
assert(out,'expected STAGED_BINARY SHARED_BINARY MANIFEST ORIGINAL_PNG NEW_DIR')
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex')
const file=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const first=file('staged-qk-b70.json')
const second=file('shared-speed-b70.json')
const original=file('speed-kernels-b70.json').results.find(r=>r.name==='fullcoat')
const target=first.results.find(r=>r.name==='fullcoat')
assert.equal(sha(staged),first.binary_sha256.candidate)
assert.equal(sha(shared),second.binary_sha256.candidate)
assert.equal(sha(image),original.reference_png_sha256[0])
mkdirSync(out)
copyFileSync(image,join(out,'reference.png'))
const {name,model,width,height,steps,scheduler,seed}=target
const jobs=join(out,'edit.json')
writeFileSync(jobs,JSON.stringify([{name,model,width,height,steps,scheduler,seed,sampler:'euler',
  prompt:original.prompt,reference:['reference.png']}]))
const weights=Object.values(JSON.parse(readFileSync(join(dirname(manifest),'flux3-int8.json'))).components)
  .flat().map(x=>join(dirname(manifest),x.path))
const results=[]
for (let i=0;i<6;++i) {
  for (const exe of i%2?[shared,staged]:[staged,shared]) {
    const build=exe===shared?'shared':'staged'
    for (const path of weights) execFileSync('fadvise',['--advice','dontneed',path])
    const cache=JSON.parse(execFileSync('fincore',['--bytes','--json','-o','RES',...weights])).fincore
    assert(cache.every(r=>r.res===0))
    const dir=join(out,build+i)
    execFileSync(exe,['generate',manifest,'@embedded',dir,'--jobs',jobs,'--mode','speed'],
      {timeout:120000,stdio:['ignore','ignore','inherit']})
    const {preflight_ms,results:[row]}=JSON.parse(readFileSync(join(dir,'report.json')))
    const {through_png_s,dit_load_ms,encoder_ms,decode_ms,denoise_ms,rgb_sha256,noise_sha256}=row
    assert.equal(rgb_sha256,target.candidate_rgb_sha256)
    assert.equal(noise_sha256,target.noise_sha256)
    results.push({build,warmup:i===0,preflight_ms,through_png_s,dit_load_ms,encoder_ms,decode_ms,denoise_ms,
      total_s:through_png_s+preflight_ms/1000,rgb_sha256,noise_sha256})
    console.log(build,i,through_png_s)
  }
}
const summary = build=>stats(results.filter(r=>r.build===build && !r.warmup).map(r=>r.total_s))
writeFileSync(join(out,'result.json'),JSON.stringify({date:new Date().toISOString().slice(0,10),
  input_sha256:sha(image),page_cache:'cold',staged:summary('staged'),shared:summary('shared'),results},null,2)+'\n')

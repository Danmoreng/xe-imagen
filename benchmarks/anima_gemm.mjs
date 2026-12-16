// SPDX-License-Identifier: Apache-2.0
// Run with the comparison build. Five paired fresh processes per profile
// and implementation, alternating launch order to limit thermal bias.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const [binary, manifest, dir] = process.argv.slice(2)
assert(dir, 'node benchmarks/anima_gemm.mjs BINARY MANIFEST NEW_DIRECTORY')
const source = name => JSON.parse(readFileSync(new URL(name+'.json',import.meta.url)))
const history = source('anima-b70')
const original = [...source('anima'), ...history.additional_scenes.map(x=>x.job),
  ...history.additional_prompt_checks.map(x=>x.job)]
assert.equal(original.length, 11)
const held = source('holdout').text
const jobs = [{...original[0],name:'cold'},...original,...held.map(({name,prompt,seed})=>({
  model:'anima',name:'holdout-'+name,prompt,seed,width:1024,height:1024,steps:10
}))]
// Keep the cold prompt distinct from the first warm scene.
jobs[0].prompt = 'A white lighthouse on a rocky coast at sunrise'
assert.equal(new Set(jobs.map(x=>x.name)).size,22)
mkdirSync(dir)
const save = (file,obj) => writeFileSync(join(dir,file+'.json'),JSON.stringify(obj,null,2)+'\n')
save('jobs',jobs)
const sha256 = createHash('sha256').update(readFileSync(binary)).digest('hex')
const runs = [], pairs = []
for (let round=0; round<5; ++round) {
  for (const mode of ['quality','speed']) {
    const order = (round+Number(mode==='speed'))%2 ? ['uniform','split'] : ['split','uniform']
    for (const path of order) {
      const label = mode+'-'+path+'-'+round
      console.log(new Date().toISOString(), label)
      execFileSync(binary,['generate',manifest,'@embedded',join(dir,label),'--jobs',join(dir,'jobs.json'),'--mode',mode],
        {env:{...process.env,XE_IMAGEGEN_ANIMA_UNIFORM:path==='uniform'?'1':'0'},stdio:['ignore','ignore','inherit']})
      const report = JSON.parse(readFileSync(join(dir,label,'report.json')))
      assert.equal(report.uniform_gemm,path==='uniform')
      assert(report.complete && report.results.length===jobs.length)
      const rows = report.results.map((r,i)=>{
        const job = jobs[i]
        for(const [key,value] of Object.entries(job)) assert.deepEqual(r[key],value,key)
        assert.equal(r.profile,mode)
        assert.equal(r.conditioning_reused,false)
        assert.equal(r.int8_steps, mode==='speed' ? r.eval_sigmas.filter(s=>s<=.75).length : 0)
        const {name,through_png_s,denoise_ms,load_ms,rgb_sha256,noise_sha256,png} = r
        return {name,through_png_s,denoise_ms,load_ms,rgb_sha256,noise_sha256,png}
      })
      const first = runs.find(r=>r.path===path && r.mode===mode)
      if(first) rows.forEach((r,i)=>assert.equal(r.rgb_sha256,first.rows[i].rgb_sha256))
      runs.push({path,mode,round,rows})
      save('runs',{sha256,runs})
    }
    const [a,b] = ['split','uniform'].map(path=>runs.find(r=>r.mode===mode && r.path===path && r.round===round))
    a.rows.forEach((r,i)=>{
      assert.equal(r.noise_sha256,b.rows[i].noise_sha256)
      if(!round && i) pairs.push({name:mode+'-'+r.name,
        ocr:held.find(x=>'holdout-'+x.name===r.name)?.ocr,
        reference:mode+'-split-0/'+r.png,candidate:mode+'-uniform-0/'+b.rows[i].png})
    })
  }
  if(!round) save('pairs',pairs)
}

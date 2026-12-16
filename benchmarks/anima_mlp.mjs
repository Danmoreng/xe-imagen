// SPDX-License-Identifier: Apache-2.0
// Isolate the BF16 MLP contraction with benchmarks/anima-mlp.patch.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {dirname,join,resolve} from 'node:path'
import {comfy} from './run_comfy.mjs'

const [binary,manifest,root,reference]=process.argv.slice(2).map(p=>resolve(p))
assert(root,'expected BINARY IDEOGRAM_MANIFEST RUN_DIR [COMFY_DIR]')
const read=p=>JSON.parse(readFileSync(p))
const save=(name,data)=>writeFileSync(join(root,name+'.json'),JSON.stringify(data,null,2)+'\n')
const held=read(new URL('holdout.json',import.meta.url)).text
const [island]=read(new URL('anima.json',import.meta.url))
const jobs=[{...island,name:'load'}]
for (const [width,height] of [[512,768],[640,640],[960,640],[1152,768],[1280,768],[1024,1024],[1408,1408]]) {
  for (const name of ['arches','watch']) {
    const scene=held.find(x=>x.name===name)
    jobs.push({...island,width,height,name:name+'-'+width,seed:scene.seed,prompt:scene.prompt})
  }
}
if (reference) {
  assert.deepEqual(read(join(root,'jobs.json')),jobs)
  const dir=join(root,'reference')
  mkdirSync(dir)
  const record={samples:[]}
  await comfy('deterministic',reference,dirname(manifest),jobs,dir,record)
  save('reference',record)
  const pairs=[]
  for(const mode of ['quality','speed']) for(const path of ['split','uniform']) {
    const base=mode+'-'+path+'-0'
    const report=read(join(root,base,'report.json'))
    report.results.forEach((row,i)=>{
      if(i) pairs.push({name:mode+'-'+path+'-'+jobs[i].name,
        reference:'reference/output/'+record.samples[i].png,candidate:base+'/'+row.png})
    })
  }
  save('pairs',pairs)
} else {
  mkdirSync(root)
  save('jobs',jobs)
  const binary_sha256=createHash('sha256').update(readFileSync(binary)).digest('hex')
  function run(mode,path,label) {
    console.log(new Date().toISOString(),label)
    const out=join(root,label)
    execFileSync(binary,['generate',manifest,'@embedded',out,'--jobs',join(root,'jobs.json'),'--mode',mode],
      {env:{...process.env,XE_IMAGEGEN_MLP_UNIFORM:path==='uniform'?'1':'0'},stdio:['ignore','ignore','inherit']})
    const report=read(join(out,'report.json'))
    assert(report.complete && report.results.length===jobs.length)
    return report.results.map((r,i)=>{
      for(const [k,v] of Object.entries(jobs[i])) assert.deepEqual(r[k],v,k)
      assert.equal(r.profile,mode)
      assert.equal(r.conditioning_reused,false)
      const tiles=Math.ceil(r.width*r.height/65536)
      const active=tiles>=6 && tiles!==10 && tiles%4!==0
      const {name,denoise_ms,through_png_s,mlp_candidates,mlp_splits,noise_sha256,rgb_sha256}=r
      assert.equal(mlp_candidates,active?(r.steps-r.int8_steps)*28:0)
      assert.equal(mlp_splits,path==='split'?mlp_candidates:0)
      return {name,tiles,denoise_ms,through_png_s,mlp_candidates,mlp_splits,noise_sha256,rgb_sha256}
    })
  }
  const start=performance.now()
  for(let n=0;performance.now()-start<60000;n++) run('quality','split','warmup-'+n)
  const runs=[]
  for(let round=0;round<5;round++) for(const mode of ['quality','speed']) {
    const paths=(round+Number(mode==='speed'))%2?['uniform','split']:['split','uniform']
    for(const path of paths) {
      const rows=run(mode,path,mode+'-'+path+'-'+round)
      for(const prev of runs.filter(x=>x.mode===mode)) rows.forEach((row,i)=>{
        assert.equal(row.noise_sha256,prev.rows[i].noise_sha256)
        if(prev.path===path || !row.mlp_candidates) assert.equal(row.rgb_sha256,prev.rows[i].rgb_sha256)
      })
      runs.push({mode,path,round,rows})
      save('runs',{binary_sha256,runs})
    }
  }
}

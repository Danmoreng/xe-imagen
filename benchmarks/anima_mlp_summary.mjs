// SPDX-License-Identifier: Apache-2.0
// Usage: node benchmarks/anima_mlp_summary.mjs RUN_DIR > report.json
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {stats} from './run_comfy.mjs'

const read=name=>JSON.parse(readFileSync(join(process.argv[2],name+'.json')))
const {binary_sha256,runs}=read('runs')
const jobs=read('jobs'), scores=read('scores'), reference=read('reference')
assert.equal(jobs.length,15)
assert.equal(reference.samples.length,jobs.length)
assert.equal(runs.length,20)
assert.equal(scores.length,56)
const timing=[]
for(const mode of ['quality','speed']) {
  const arms=['split','uniform'].map(path=>{
    const rounds=runs.filter(r=>r.path===path && r.mode===mode)
    assert.deepEqual(rounds.map(r=>r.round),[0,1,2,3,4])
    for(const run of rounds) {
      assert.deepEqual(run.rows.map(r=>r.name),jobs.map(j=>j.name))
      for(const [i,row] of run.rows.entries()) {
        const job=jobs[i]
        assert.equal(row.rgb_sha256,rounds[0].rows[i].rgb_sha256)
        if(!i) continue
        const score=scores.find(s=>s.name===mode+'-'+path+'-'+job.name)
        assert.equal(score.candidate_rgb_sha256,row.rgb_sha256)
        assert.equal(score.width,job.width)
        assert.equal(score.height,job.height)
        assert.equal(reference.samples[i].seed,job.seed)
        assert.equal(score.reference_rgb_sha256,scores.find(s=>s.name==='quality-split-'+job.name).reference_rgb_sha256)
      }
    }
    return rounds
  })
  for(let i=1;i<jobs.length;i+=2) {
    const {width,height}=jobs[i]
    const tiles=Math.ceil(width*height/65536)
    const active=tiles>=6 && tiles!==10 && tiles%4!==0
    const changes={mode,width,height,tiles,active}
    for(const metric of ['denoise_ms','through_png_s']) {
      const [split,uniform]=arms.map((rounds,a)=>rounds.map((run,r)=>{
        const pair=run.rows.slice(i,i+2)
        for(const [j,row] of pair.entries()) {
          const control=arms[0][r].rows[i+j]
          assert.equal(row.tiles,tiles)
          assert.equal(row.mlp_candidates,active?(mode==='speed'?140:280):0)
          assert.equal(row.mlp_splits,a?0:row.mlp_candidates)
          assert.equal(row.noise_sha256,control.noise_sha256)
          if(!active) assert.equal(row.rgb_sha256,control.rgb_sha256)
        }
        return (pair[0][metric]+pair[1][metric])/2
      }))
      // Compare paired round means. Quartiles use linear interpolation at n=5.
      const ratio=uniform.map((value,r)=>value/split[r])
      const {median,iqr}=stats(ratio)
      changes[metric]={split,uniform,median_change_pct:100*(median-1),iqr_pct:100*iqr}
    }
    timing.push(changes)
  }
}
const {comfy_commit,torch,device}=reference
console.log(JSON.stringify({binary_sha256,comfy_commit,torch,device,jobs,timing,scores},
  (_,v)=>typeof v==='number'?Number(v.toFixed(9)):v,2))

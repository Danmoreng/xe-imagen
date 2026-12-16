// SPDX-License-Identifier: Apache-2.0
// Measure Studio from submission through retrieval of the complete PNG.
import assert from 'node:assert/strict'
import { spawn, execFileSync } from 'node:child_process'
import { createInterface } from 'node:readline'
import { once } from 'node:events'
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

const [build,manifest,output] = process.argv.slice(2).map(p=>resolve(p))
assert(output,'node benchmarks/observatory.mjs BUILD MANIFEST NEW_DIRECTORY')
const read = p => readFileSync(p,'utf8').trim()
const cases=JSON.parse(read(new URL('../tests/fixtures/b70.json',import.meta.url))).cases
const stepsFor = model => cases.find(c=>c.job.model===model).job.steps
const materials=['brass','porcelain','wooden','glass','silver','ceramic']
const cards = readdirSync('/sys/class/drm').filter(x=>/^card\d+$/.test(x) &&
  read('/sys/class/drm/'+x+'/device/device')==='0xe223')
assert.equal(cards.length,1,'expected one Arc Pro B70')
const dir = '/sys/class/drm/'+cards[0]+'/device/hwmon'
const hw = join(dir,readdirSync(dir)[0])
const label = readdirSync(hw).find(n=>/^energy\d+_label$/.test(n) && read(join(hw,n))==='card')
assert(label,'missing board energy counter')
const counter = join(hw,label.replace('_label','_input'))
function meter() {
  const sample = () => ({energy:Number(read(counter)),time:performance.now()})
  const start = sample()
  let previous=start, peak=0, intervals=0, valid=true
  function tick() {
    const current=sample()
    const delta=current.energy-previous.energy
    if (!(delta>=0)) valid=false
    const elapsed=current.time-previous.time
    if (elapsed>=25) {
      peak=Math.max(peak,delta/(elapsed*1000))
      ++intervals
      previous=current
    }
    return current
  }
  const timer = setInterval(tick,100)
  timer.unref()
  return () => {
    clearInterval(timer)
    const end=tick()
    const seconds=(end.time-start.time)/1000, joules=(end.energy-start.energy)/1e6
    assert(valid && intervals && joules>0,'invalid energy counter or wrap')
    return {seconds,wh:joules/3600,average_w:joules/seconds,peak_interval_w:peak,intervals}
  }
}
mkdirSync(output)
const fault = join(output,'fault')
execFileSync(join(build,'test_imagegen_fault_gpu'),[resolve(import.meta.dirname,'../kernels/build'),manifest,fault],
  {stdio:'inherit',timeout:240000})
const recovery=JSON.parse(read(join(fault,'recovery.json')))
assert.equal(recovery.jobs,50)
assert.equal(recovery.before_bytes,recovery.after_bytes)
const report = {recovery,drift_bytes:recovery.after_bytes-recovery.before_bytes,
  energy_source:counter,interval_ms:100,samples:[]}
const server = spawn(join(build,'xe-imagen'),['serve','--manifest',manifest,'--port','0','--isolate'],
  {cwd:output,stdio:['ignore','pipe','inherit']})
const closed=once(server,'close')
const stop = () => server.kill('SIGTERM')
const deadline=setTimeout(stop,1000000)
process.on('SIGTERM',stop)
process.on('SIGINT',stop)
try {
  const lines=createInterface({input:server.stdout})
  const [line]=await Promise.race([once(lines,'line'),closed])
  const base=String(line).match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
  assert(base,'Studio did not publish its listening address')
  async function call(path,body) {
    const response=await fetch(base+path,{signal:AbortSignal.timeout(60000),...(body ? {
      method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)}:{})})
    const data=await response.json()
    assert(response.ok,JSON.stringify(data))
    return data
  }
  let previous=null
  for (const side of [768,1024]) for (const mode of ['quality','speed']) {
    for (const model of ['anima','flux3','ideogram']) {
      for (let i=0;i<6;++i) {
        const steps=stepsFor(model)
        const prompt=`A ${materials[i]} vase on a wooden table`
        const finish=meter()
        const {id}=await call('/v1/images',{model,mode,width:side,height:side,steps,seed:String(9570+i),prompt})
        let row
        do {
          await sleep(25)
          row=await call('/v1/images/'+id)
        } while (['queued','running','finalizing'].includes(row.state))
        assert.equal(row.state,'complete',JSON.stringify(row))
        const image=await fetch(base+row.image,{signal:AbortSignal.timeout(30000)})
        assert(image.ok && (await image.arrayBuffer()).byteLength>0)
        const power=finish()
        assert(row.peak_device_bytes>0 && row.width===side && row.height===side)
        if (i) assert(row.image_weights_reused)
        assert.equal(row.conditioning_reused,false)
        if (model==='anima' && mode==='speed') assert(row.predicted_blocks>0)
        report.samples.push({model,mode,side,previous,steps,prompt,conditioning_reused:row.conditioning_reused,
          predicted_blocks:row.predicted_blocks,kind:i?'warm':previous?'switch':'first',
          peak_device_bytes:row.peak_device_bytes,...power})
        previous=model
        writeFileSync(join(output,'partial.json'),JSON.stringify(report,null,2)+'\n')
      }
      console.log(model,mode,side,'complete')
    }
  }
  await call('/v1/unload',{})
  assert.equal((await call('/health')).resident_bytes,0)
  writeFileSync(join(output,'result.json'),JSON.stringify(report,null,2)+'\n')
} finally {
  clearTimeout(deadline)
  stop()
  const kill=setTimeout(()=>server.kill('SIGKILL'),15000)
  await closed
  clearTimeout(kill)
}

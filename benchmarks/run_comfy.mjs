// SPDX-License-Identifier: Apache-2.0
// Linux B70 paired warm benchmarks. Own a loopback-only ComfyUI process per run.
import assert from 'node:assert/strict'
import { spawn, execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { closeSync, mkdirSync, openSync, readSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const read = path => JSON.parse(readFileSync(path))
const write = (path, data) => writeFileSync(path, JSON.stringify(data, null, 2) + '\n')
const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex')
const git = (cwd, ...args) => execFileSync('git', args, { cwd, encoding:'utf8' }).trim()

export function stats(values) {
  assert(values.length >= 5 && values.every(x => Number.isFinite(x) && x > 0))
  const sorted = values.toSorted((a,b) => a-b)
  const q = p => {
    const i = p*(sorted.length-1)
    return sorted[Math.floor(i)] + (i%1)*(sorted[Math.ceil(i)]-sorted[Math.floor(i)])
  }
  return { n:values.length, min:q(0), p25:q(.25), median:q(.5), p75:q(.75), max:q(1), iqr:q(.75)-q(.25) }
}

export function graph(job, compile = false) {
  assert(['anima','ideogram','flux3'].includes(job.model))
  assert.equal(job.cfg,1)
  assert(Number.isSafeInteger(job.seed))
  const prefix = job.model === 'ideogram' ? '' : job.model+'-'
  const g = read(join(here,prefix+'comfy-api.json'))
  const input = id => g[id].inputs
  input(2).text = job.prompt
  const {width,height} = job
  Object.assign(input(5), {width,height})
  input(6).noise_seed = job.seed
  input(7).sampler_name = job.sampler
  input(8).steps = job.steps
  if (job.model === 'ideogram') {
    assert.equal(job.scheduler,'ideogram4')
    Object.assign(input(8), {width,height})
  } else input(8).scheduler = job.scheduler
  input(12).filename_prefix = 'benchmark'
  if (compile) {
    g[13] = {class_type:'TorchCompileModel',inputs:{model:['3',0],backend:'inductor'}}
    input(4).model = ['13',0]
    if (input(8).model) input(8).model = ['13',0]
  }
  return g
}

function idle() {
  const running = execFileSync('ps',['-eo','comm='],{encoding:'utf8'})
  assert(!/^(cc1plus|cc1|clang\+\+|clang|ld\.lld|ocloc|ninja|rustc)$/m.test(running),'CPU build in progress')
}

function cacheState(files,state) {
  assert(['cold','warm'].includes(state))
  const buffer = Buffer.allocUnsafe(4*1024*1024)
  for (const path of files) {
    if (state==='cold') {
      execFileSync('fadvise',['--advice','dontneed',path])
      continue
    }
    const fd = openSync(path,'r')
    try { while (readSync(fd,buffer)>0) {} } finally { closeSync(fd) }
  }
  const rows = JSON.parse(execFileSync('fincore',['--bytes','--json','-o','SIZE,RES',...files])).fincore
  assert(rows.length === files.length && rows.every(r=>r.size>0 && (state==='cold' ? r.res===0 : r.res>=r.size)),'page cache state mismatch: '+JSON.stringify(rows))
  return rows.map(({size,res},i)=>({file:basename(files[i]),size,res}))
}

export async function comfy(run, root, models, jobs, dir, record) {
  const port = Number(process.env.COMFY_PORT || 18188)
  assert(Number.isInteger(port) && port > 1024 && port <= 65535)
  const base = 'http://127.0.0.1:'+port
  const config = join(dir,'paths.yaml')
  write(config,{xe:{base_path:models, diffusion_models:'diffusion_models',text_encoders:'text_encoders',vae:'vae'}})
  const flags = ['--listen','127.0.0.1','--port',String(port),'--disable-auto-launch','--disable-all-custom-nodes',
    '--disable-metadata','--offline','--base-directory',dir,'--extra-model-paths-config',config]
  if (run === 'deterministic') flags.push('--deterministic')
  record.flags = flags.map(x=>x===dir?'$RUN':x===config?'$CONFIG':x)
  record.comfy_commit = git(root,'rev-parse','HEAD')
  record.graph_sha256 = createHash('sha256').update(JSON.stringify(graph(jobs[1],run==='compile'))).digest('hex')
  const log = openSync(join(dir,'server.log'),'wx')
  const server = spawn(process.env.PYTHON || 'python3',['main.py',...flags],{
    cwd:root, stdio:['ignore',log,log],env:{...process.env,HF_HUB_OFFLINE:'1'}
  })
  closeSync(log)
  const closed = once(server,'close')
  const shutdown = () => server.kill('SIGINT')
  process.on('SIGTERM',shutdown)
  process.on('SIGINT',shutdown)
  const request = async (path,body) => {
    assert(server.exitCode===null && !server.signalCode,'ComfyUI exited, inspect server.log')
    const response = await fetch(base+path,{signal:AbortSignal.timeout(30000),...(body ? {
      method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)
    }:{})})
    assert(response.ok, await response.clone().text())
    return response.json()
  }
  try {
    let system
    for (let i=0; i<180 && !system; ++i) {
      await sleep(500)
      try { system = await request('/system_stats') }
      catch (err) { if (err.cause?.code !== 'ECONNREFUSED') throw err }
    }
    assert(system?.system.argv.includes(config),'failed to start private ComfyUI')
    assert(system.devices.some(d=>d.type==='xpu'),'expected PyTorch XPU')
    record.device = system.devices.map(d=>d.name)
    record.torch = system.system.pytorch_version
    for (const [i,job] of jobs.entries()) {
      idle()
      const prompt = graph(job,run==='compile')
      const {prompt_id:id} = await request('/prompt',{prompt})
      assert(id)
      let history
      for (let n=0; n<6000 && !history; ++n) {
        await sleep(100)
        history = (await request('/history/'+id))[id]
      }
      assert.equal(history?.status.status_str,'success','see server.log')
      assert.deepEqual(history.prompt[2],prompt)
      const times = Object.fromEntries(history.status.messages.map(([event,data])=>[event,data.timestamp]))
      const cached = history.status.messages.find(([k])=>k==='execution_cached')?.[1].nodes || []
      assert(!cached.includes('9') && !cached.includes('11') && !cached.includes('12'))
      const seconds = (times.execution_success-times.execution_start)/1000
      assert(seconds>0)
      const [image] = history.outputs[12].images
      assert(image.type==='output' && !image.subfolder && basename(image.filename)===image.filename)
      const path = join(dir,'output',image.filename)
      record.samples.push({seed:job.seed,warmup:i===0,through_png_s:seconds,cached,png:image.filename,sha256:sha(path)})
      write(join(dir,'partial.json'),record)
    }
  } finally {
    process.off('SIGTERM',shutdown)
    process.off('SIGINT',shutdown)
    shutdown()
    const kill = setTimeout(()=>server.kill('SIGKILL'),15000)
    await closed
    clearTimeout(kill)
  }
}

async function main() {
  const [run,model,source,manifest,directory,n='5'] = process.argv.slice(2)
  assert(directory && ['default','deterministic','compile','quality','speed'].includes(run),
    'run_comfy.mjs default|deterministic|compile|quality|speed MODEL COMFY_DIR_OR_XE_BINARY IDEOGRAM_MANIFEST NEW_DIR [N]')
  const count = Number(n)
  assert(Number.isInteger(count) && count>=5 && count<=100)
  const fixture = read(join(here,'../tests/fixtures/b70.json')).cases.find(c=>c.job.model===model)
  assert(fixture)
  const models = dirname(resolve(manifest)), dir = resolve(directory)
  const file = model==='ideogram' ? resolve(manifest) : join(models,fixture.manifest)
  assert.equal(sha(file),fixture.manifest_sha256)
  const weights = Object.values(read(file).components).flat()
  const template = graph(fixture.job)
  const names = [template[1].inputs.clip_name, template[3].inputs.unet_name, template[10].inputs.vae_name]
  assert.deepEqual(weights.map(w=>basename(w.path)).sort(),names.sort())
  const workload = process.env.WORKLOAD || 'repeat'
  assert(['repeat','vary'].includes(workload))
  const jobs = Array.from({length:count+1},(_,i)=>({...fixture.job,seed:fixture.job.seed+i-1,
    prompt:fixture.job.prompt+(workload==='vary' ? ' Scene number '+(i+1)+'.' : '')}))
  const noMod = process.env.NO_MOD_CACHE==='1' && model==='anima'
  idle()
  mkdirSync(dir)
  write(join(dir,'jobs.json'),jobs)
  const cache = process.env.PAGE_CACHE || 'cold'
  const files = weights.map(w=>join(models,w.path))
  for (const [i,path] of files.entries()) {
    const digest=execFileSync('openssl',['dgst','-sha256','-r',path],{encoding:'utf8'}).slice(0,64)
    assert.equal(digest,weights[i].sha256,basename(path))
  }
  const record = {run,model,workload,noMod,date:new Date().toISOString().slice(0,10),commit:git(here,'rev-parse','HEAD'),
    harness_sha256:sha(fileURLToPath(import.meta.url)),manifest_sha256:sha(file),job:fixture.job,
    page_cache:cache,files:cacheState(files,cache),samples:[]}
  if (run==='quality' || run==='speed') {
    record.binary_sha256 = sha(source)
    const out = join(dir,'native')
    execFileSync(resolve(source),['generate',resolve(manifest),'@embedded',out,'--png-compression','4',...(noMod?['--no-mod-cache']:[]),
      '--jobs',join(dir,'jobs.json'),'--mode',run],{stdio:['ignore','ignore','inherit'],timeout:900000})
    const report = read(join(out,'report.json'))
    assert(report.complete && report.results.length===jobs.length)
    for (const [i,row] of report.results.entries()) {
      assert.equal(row.seed,jobs[i].seed)
      assert.equal(row.png_compression,4)
      assert.equal(row.prompt,jobs[i].prompt)
      if (noMod) assert.equal(row.modulation_hits,0)
      if (workload==='vary') assert.equal(row.conditioning_reused,false)
      for (const key of ['through_png_s','through_decode_s','tokenize_ms','load_ms','encode_ms',
        'denoise_ms','decode_ms','png_write_ms','peak_device_bytes'])
        assert(Number.isFinite(row[key]) && row[key]>=0,key)
      for (const key of ['noise_sha256','rgb_sha256']) assert.match(row[key],/^[0-9a-f]{64}$/)
      assert(row.png && row.through_png_s>=row.through_decode_s && row.through_decode_s>0)
      const sample = {warmup:i===0,conditioning_reused:row.conditioning_reused,modulation_hits:row.modulation_hits}
      for (const key of ['seed','through_png_s','through_decode_s','tokenize_ms','load_ms','encode_ms',
        'denoise_ms','decode_ms','png_write_ms','peak_device_bytes','noise_sha256','rgb_sha256','png'])
        sample[key] = row[key]
      record.samples.push(sample)
    }
  } else await comfy(run,resolve(source),models,jobs,dir,record)
  idle()
  record.stats = stats(record.samples.slice(1).map(s=>s.through_png_s))
  write(join(dir,'result.json'),record)
  console.log(run,model,record.stats)
}
if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) await main()

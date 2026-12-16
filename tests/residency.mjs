// SPDX-License-Identifier: Apache-2.0
// Optional integration test. Reserve the B70 exclusively before running it.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const highres = process.argv.includes('--highres')
const [binary, manifest] = process.argv.slice(2,4).map(p => resolve(p))
assert(binary && manifest, 'Pass the xe-imagen executable and model manifest')
const cwd = mkdtempSync(join(tmpdir(), 'xe-residency-'))
writeFileSync(join(cwd,'admit'), '#!/bin/sh\ntest ! -f occupied\n', {mode:0o700})
const proc = spawn(binary, ['serve','--manifest',manifest,'--port','0','--isolate','--preload','speed','--session-check',join(cwd,'admit')],
  { cwd, stdio:['ignore','pipe','inherit'] })
const ended = once(proc,'exit')
const deadline = setTimeout(() => proc.kill('SIGKILL'), highres ? 480000 : 180000)
try {
  const [line] = await Promise.race([once(proc.stdout,'data'),ended])
  const base = String(line).match(/http:\/\/127\.0\.0\.1:\d+/)[0]
  async function call(path, body, expected=200) {
    const response = await fetch(base+path, body === undefined ? {} : {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
    })
    const data = await response.json()
    assert.equal(response.status,expected,path+' '+JSON.stringify(data))
    return data
  }
  async function render(mode, switched) {
    const job = await call('/v1/images', {
      mode, width:768, height:768, steps:2, seed:'42', prompt:'A ceramic vase on a wooden table'
    },202)
    await call('/v1/sleep',{},409)
    for (;;) {
      const row = await call('/v1/images/'+job.id)
      if (['queued','running','finalizing'].includes(row.state)) { await delay(50); continue }
      assert.equal(row.state,'complete',JSON.stringify(row))
      assert.equal(row.profile, mode)
      assert.equal(row.full_network, true)
      assert.equal(row.int8_steps, mode === 'speed' ? 2 : 0)
      assert.equal(row.approximations.includes('w8a8'), mode === 'speed')
      assert.equal(row.mode_switched,switched)
      assert.equal(row.image_weights_reused,!switched)
      assert(row.encoder_weights_reused)
      const png = await fetch(base+row.image)
      assert.equal(png.status,200)
      return Buffer.from(await png.arrayBuffer())
    }
  }
  while ((await call('/health')).busy) await delay(100)
  const loaded = await call('/health')
  assert.ok(['verified','experimental'].includes(loaded.support_tier))
  assert.equal(loaded.mode,'speed',JSON.stringify(loaded))
  assert(loaded.isolated && loaded.encoder_resident_bytes > 0)
  const speed = await render('speed',false)
  async function waitFor(id, match) {
    for (let i=0;i<(highres ? 6000 : 650);i++) {
      const job = await call('/v1/images/'+id)
      if (match(job)) return job
      assert(['queued','running','cancelling','finalizing'].includes(job.state),JSON.stringify(job))
      await delay(50)
    }
    assert.fail('Timed out waiting for '+id)
  }
  const input = { prompt:'A ceramic vase on a wooden table', mode:'speed', seed:'42',
    width:768, height:768, steps:2 }
  if (process.argv.includes('--anima')) {
    const { models, model_profiles } = await call('/v1/options')
    assert(models.includes('anima'))
    assert.equal(model_profiles.anima.layout, 'none')
    const request = { ...input, model:'anima', width:768, height:512, steps:8,
      prompt:'A red train over blue water, (sunset:1.1), watercolor, ink outlines.' }
    await call('/v1/images', { ...request, reference_png:speed.toString('base64') }, 400)
    const runAnima = async (mode, reused, {steps = request.steps, hits = reused ? steps : 0,
                                            conditioning = reused, ...overrides} = {}) => {
      const job = await call('/v1/images', { ...request, mode, steps, ...overrides }, 202)
      const row = await waitFor(job.id, j => j.state === 'complete')
      assert.equal(row.image_weights_reused, reused)
      assert.equal(row.conditioning_reused, conditioning)
      assert.equal(row.denoiser_calls, steps)
      assert.equal(row.modulation_hits, hits)
      const predicted = mode === 'speed' && steps === request.steps ? 3 : 0
      assert.equal(row.profile, mode)
      assert.equal(row.precision, predicted ? 'bf16+int8' : 'bf16')
      assert.equal(row.full_network, !predicted)
      assert.deepEqual(row.approximations, predicted ? ['w8a8','residual_prediction'] : [])
      assert.equal(row.predicted_blocks, predicted)
      assert.equal(row.int8_steps, predicted ? steps / 2 : 0)
      assert.equal(row.transformer_blocks, 28 * steps - predicted)
      assert.equal((await call('/health')).model, 'anima')
      const item = (await call('/v1/gallery')).images.find(i => i.id === job.id)
      assert.equal(item.recipe.model, 'anima')
      assert.equal(item.recipe.precision, mode)
      return Buffer.from(await (await fetch(base + row.image)).arrayBuffer())
    }
    const original = await runAnima('quality', false)
    const bf16Bytes = (await call('/health')).resident_bytes
    const accelerated = await runAnima('speed', true)
    const mixedBytes = (await call('/health')).resident_bytes
    assert(mixedBytes > bf16Bytes + 1024 ** 3)
    assert(accelerated.equals(await runAnima('speed', true)))
    assert(original.equals(await runAnima('quality', true)))
    assert.equal((await call('/health')).resident_bytes, bf16Bytes)
    const short = await runAnima('speed', true, {steps:3, hits:1})
    assert(short.equals(await runAnima('quality', true, {steps:3})))
    // A different prompt, seed and size can reuse the same modulation table.
    await runAnima('quality', true, {prompt:'A green lighthouse', seed:'67', width:384, height:256, conditioning:false})
    await call('/v1/unload', {})
    const ready = await call('/v1/load', {model:'anima', mode:'speed'})
    assert.equal(ready.model, 'anima')
    assert(accelerated.equals(await runAnima('speed', true, {hits:0, conditioning:false})))
    // The 33-step grid shares sigma 1 with the 8-step grid, then fills all 32 slots.
    await runAnima('quality', true, {steps:33, width:384, height:256, hits:1})
    assert(original.equals(await runAnima('quality', true, {hits:0})))
    assert(ready.encoder_resident_bytes > 0)
    const back = await call('/v1/images', input, 202)
    const row = await waitFor(back.id, j => j.state === 'complete')
    assert(speed.equals(Buffer.from(await (await fetch(base + row.image)).arrayBuffer())))
    console.log('Anima text to image, mode reuse, preload and Ideogram round trip passed.')
  }
  if (process.argv.includes('--flux3')) {
    const { models, model_profiles } = await call('/v1/options')
    assert(models.includes('flux3'))
    assert.deepEqual(model_profiles.flux3.samplers, ['euler','er_sde'])
    assert.deepEqual(model_profiles.flux3.schedulers, ['simple','custom'])
    assert.equal(model_profiles.flux3.max_references, 10)
    assert.equal(model_profiles.flux3.steps, 16)
    assert.equal(model_profiles.flux3.guidance, false)
    assert.equal(model_profiles.flux3.caption, 'description')
    const renderFlux = async (mode, reused) => {
      const job = await call('/v1/images', {...input, mode, model:'flux3'}, 202)
      const row = await waitFor(job.id, j => j.state === 'complete')
      assert.equal(row.image_weights_reused, reused)
      assert.equal(row.conditioning_reused, reused)
      assert.equal(row.profile, mode)
      assert.equal(row.int8_steps, mode === 'speed' ? input.steps : 0)
      assert.equal(row.full_network, true)
      assert(!row.approximations.includes('tile_skip'))
      assert.equal(row.transformer_blocks, 38 * input.steps)
      assert.equal(row.int8_attention_blocks, 0)
      assert.equal(row.fused_norm_blocks, mode === 'speed' ? row.transformer_blocks : 0)
      assert.equal(row.denoiser_calls, input.steps)
      const item = (await call('/v1/gallery')).images.find(i => i.id === job.id)
      assert.equal(item.recipe.model, 'flux3')
      return Buffer.from(await (await fetch(base + row.image)).arrayBuffer())
    }
    const fast = await renderFlux('speed', false)
    assert(fast.equals(await renderFlux('speed', true)))
    const reference = fast.toString('base64')
    const edit = { ...input, model:'flux3', reference_png: [reference,reference] }
    const a = await call('/v1/images', edit, 202)
    const result = await waitFor(a.id, j => j.state === 'complete')
    assert(result.conditioning_reused)
    assert.equal(result.reference_rows, 2 * 48 * 48)
    assert.equal(result.transformer_blocks, 43 * input.steps)
    // Two 768px references cross the packing threshold even before joint attention.
    assert.equal(result.int8_attention_blocks, (5 + 28) * input.steps)
    assert.equal(result.fused_norm_blocks, result.transformer_blocks)
    assert.equal(result.vae_cache_hits,1)
    assert.equal(result.reference_cache_hits, 0)
    const reuse = { ...edit, steps:16 }
    const before = (await call('/health')).resident_bytes
    const renderCached = async () => {
      const queued = await call('/v1/images', reuse, 202)
      const row = await waitFor(queued.id, j => j.state === 'complete')
      assert.equal(row.reference_cache_hits, 8)
      assert.equal(row.int8_attention_blocks, 8 * (5 + 28) + 8 * 2)
      assert.equal(row.fused_norm_blocks, row.transformer_blocks)
      assert.equal(row.residual_cache_hits, 8)
      assert.equal(row.residual_predictions, 8)
      const kvBytes = row.reference_rows * (3072 * 3 + 24 * 4)
      const residualBytes = (48 * 48 + 80) * 3072 * 2
      assert.equal(row.reference_cache_bytes, 2 * (kvBytes + residualBytes))
      assert.equal(row.reference_rows, result.reference_rows)
      assert.equal(row.references_scaled, false)
      assert.equal(row.denoiser_calls, reuse.steps)
      assert.equal(row.transformer_blocks, 43 * reuse.steps - row.reference_cache_hits * 5 - row.residual_cache_hits * 26)
      const item = (await call('/v1/gallery')).images.find(i => i.id === queued.id)
      assert.equal(item.recipe.referenceCache, undefined)
      assert.equal(item.referenceCacheHits, 8)
      assert.equal((await call('/health')).resident_bytes, before)
      return Buffer.from(await (await fetch(base + row.image)).arrayBuffer())
    }
    const single = { ...reuse, reference_png: [reference] }
    const checkEdit = async (job, hits, residual, predictions = 0) => {
      const queued = await call('/v1/images', job, 202)
      const row = await waitFor(queued.id, j => j.state === 'complete')
      assert.equal(row.skipped_blocks, 5*hits + 26*residual)
      assert.equal(row.predicted_blocks, 26*predictions)
      assert.equal(row.full_network, !hits)
      assert.equal(row.approximations.includes('reference_cache'), hits > 0)
      assert.equal(row.reference_cache_hits, hits)
      assert.equal(row.residual_cache_hits, residual)
      assert.equal(row.residual_predictions, predictions)
      assert.equal(row.denoiser_calls, job.steps)
      assert.equal(row.transformer_blocks, 43 * job.steps - 5 * hits - 26 * residual)
      // Only the joint sequence can cross the packing threshold with this reference.
      const speed = job.mode === 'speed'
      const packed = speed && job.width * job.height / 256 + row.reference_rows + 80 >= 4096
      assert.equal(row.int8_attention_blocks, packed ? 28 * job.steps - 26 * residual : 0)
      assert.equal(row.fused_norm_blocks, speed ? row.transformer_blocks : 0)
      if (!hits) assert.equal(row.reference_cache_bytes, 0)
      if (hits && !residual) {
        const bytesPerRow = packed ? 3072 * 3 + 24 * 4 : 3072 * 4
        assert.equal(row.reference_cache_bytes, 28 * row.reference_rows * bytesPerRow)
      }
    }
    await checkEdit(single, 11, 11, 8)
    await checkEdit({ ...single, steps: 8 }, 3, 0)
    await checkEdit({ ...single, width: 512, height: 512, steps: 8 }, 3, 0)
    const firstEdit = await renderCached()
    const stopped = await call('/v1/images', reuse, 202)
    await waitFor(stopped.id, j => j.progress.phase === 'sampling' && j.progress.step >= 3)
    await call('/v1/images/'+stopped.id+'/cancel', {}, 202)
    await waitFor(stopped.id, j => j.state === 'cancelled')
    assert.equal((await call('/health')).resident_bytes, before)
    assert(firstEdit.equals(await renderCached()))
    const mask = await call('/v1/images', {...edit, reference_png:reference, init_png:reference,
      denoise:0.5, noise_mask_png:reference, snapback:true, mask_channel:'red'},202)
    const painted = await waitFor(mask.id, j => j.state === 'complete')
    assert.equal(painted.reference_rows,48 * 48)
    const {prompt, ...layout} = edit
    const moved = await call('/v1/images', {...layout,structured:{high_level_description:prompt,
      elements:[{desc:'blue vase',crop:[100,100,800,400],bbox:[100,500,800,800],reference_index:1}]}},202)
    await waitFor(moved.id, j => j.state === 'complete')
    const expand = await call('/v1/expand', {prompt:'Make the vase blue.', reference_png:reference,
      mode:'speed',model:'flux3'},202)
    const caption = await waitFor(expand.id, j => j.state === 'complete')
    assert(caption.caption.trim().length > 10 && !caption.caption.trim().startsWith('{'))
    await renderFlux('quality', false)
    await checkEdit({ ...single, mode:'quality' }, 0, 0)
    await call('/v1/unload', {})
    const ready = await call('/v1/load', {model:'flux3', mode:'speed'})
    assert.equal(ready.model, 'flux3')
    assert.equal(ready.mode, 'speed')
    assert(ready.encoder_resident_bytes > 0)
    const back = await call('/v1/images', input, 202)
    const row = await waitFor(back.id, j => j.state === 'complete')
    assert(!row.image_weights_reused)
    assert(speed.equals(Buffer.from(await (await fetch(base + row.image)).arrayBuffer())))
    console.log('FLUX.3 mode changes, prompt reuse, gallery and Ideogram round trip passed.')
  }
  const cached = {...input,steps:12,cache_threshold:1}
  const submitCached = async () => {
    const job = await call('/v1/images',cached,202)
    const result = await waitFor(job.id,j=>j.state==='complete')
    assert.equal(result.denoiser_calls,cached.steps)
    assert.equal(result.cache_reused.length,result.cache_hits)
    assert(result.cache_hits > 0)
    assert.equal(result.full_network, false)
    assert.equal(result.skipped_blocks, result.cache_hits*32)
    assert(result.approximations.includes('residual_reuse'))
    assert.equal(result.transformer_blocks,34*cached.steps-32*result.cache_hits)
    assert.deepEqual(result.cache_reused,result.cache_probes.filter((_,k)=>result.cache_scores[k]<=1))
    return Buffer.from(await (await fetch(base+result.image)).arrayBuffer())
  }
  const cachedPng = await submitCached()
  const resident = (await call('/health')).resident_bytes
  const interrupted = await call('/v1/images',cached,202)
  await waitFor(interrupted.id,j=>j.progress.phase==='sampling' && j.progress.step>=5)
  await call('/v1/images/'+interrupted.id+'/cancel',{},202)
  await waitFor(interrupted.id,j=>j.state==='cancelled')
  assert.equal((await call('/health')).resident_bytes,resident)
  assert(cachedPng.equals(await submitCached()))
  assert.equal((await call('/health')).resident_bytes,resident)
  console.log('Adaptive cache decisions, cancellation, memory release and repeat PNG passed.')
  const first = await call('/v1/images',{...input,steps:40},202)
  const sampling = await waitFor(first.id, j=>j.progress.phase==='sampling' && j.progress.step>0)
  assert.equal(sampling.progress.total,40)
  const {jobs} = await call('/v1/images',{...input,seed:'18446744073709551615',batch:3},202)
  assert.deepEqual(jobs.map(j=>j.seed),['18446744073709551615','0','1'])
  const cancel = (job,status=200) => call('/v1/images/'+job.id+'/cancel',{},status)
  assert.equal((await cancel(jobs[1])).state,'cancelled')
  const last = await call('/v1/images',input,202)
  const queue = await call('/v1/queue')
  assert.equal(queue.running.id,first.id)
  assert.deepEqual(queue.pending.map(j=>j.id),[jobs[0].id,jobs[2].id,last.id])
  assert.equal((await call('/v1/images/'+last.id)).position,3)
  await call('/v1/images',{...input,batch:13},429)
  await call('/v1/sleep',{},409)
  assert.equal((await cancel(first,202)).state,'cancelling')
  await waitFor(first.id,j=>j.state==='cancelled')
  assert.equal((await fetch(base+'/v1/images/'+first.id+'.png')).status,404)
  const done = await waitFor(last.id,j=>j.state==='complete')
  assert(done.image_weights_reused)
  assert(speed.equals(Buffer.from(await (await fetch(base+done.image)).arrayBuffer())))
  assert.deepEqual((await call('/v1/queue')).recent.slice(0,3).map(j=>j.id),[last.id,jobs[2].id,jobs[0].id])
  await cancel(last,409)
  const many = (await call('/v1/images',{...input,batch:16,steps:12},202)).jobs
  await waitFor(many[0].id,j=>j.state==='running')
  assert.equal((await call('/v1/queue/clear',{})).cancelled,15)
  assert.equal((await call('/v1/queue')).running.id,many[0].id)
  await cancel(many[0],202)
  await waitFor(many[0].id,j=>j.state==='cancelled')
  assert.equal((await call('/health')).busy,false)
  console.log('Sampling progress, capacity, FIFO order, batch seeds, cancellation and clear passed.')
  // Simulate the text engine taking ownership without touching another service.
  writeFileSync(join(cwd,'occupied'),'')
  const queued = await Promise.all(Array.from({length:6}, (_, i) =>
    call('/v1/images',{...input,seed:String(100+i)},202)))
  for (let i=0;i<80 && !(await call('/v1/queue')).waiting_for_gpu;i++) await delay(50)
  const waiting = await call('/v1/queue')
  assert.equal(waiting.waiting_for_gpu,true)
  assert.equal(waiting.running,null)
  assert.equal(waiting.pending.length,6)
  assert.equal((await call('/health')).resident_bytes,0)
  for (const job of queued) await cancel(job)
  const reference = speed.toString('base64')
  const edits = (await call('/v1/images',{...input,batch:2,reference_png:reference,sampler:'heun'},202)).jobs
  await cancel(edits[0])
  rmSync(join(cwd,'occupied'))
  const edit = await waitFor(edits[1].id,j=>j.state==='complete')
  assert.equal(edit.seed,'43')
  assert(edit.image)
  assert.equal((await call('/v1/queue')).waiting_for_gpu,false)
  console.log('Concurrent submissions, GPU handoff and resumed batch edit passed.')
  const quality = await render('quality',true)
  if (highres) {
    // Exercise live resizing, as opposed to a CLI batch's shared maximum arena.
    const before = (await call('/health')).encoder_resident_bytes
    assert(before > 0)
    const large = await call('/v1/images',{...input,mode:'quality',prompt:'A green glass vase',
      width:4096,height:4096,steps:1},202)
    const tiles = new Set()
    const result = await waitFor(large.id, job=>{
      if (job.progress.phase==='decoding' && job.progress.total===9) tiles.add(job.progress.step)
      return job.state==='complete'
    })
    console.log('4096² Quality, cache before / evicted / retained (bytes), tiles observed:',
      before,result.encoder_evicted_bytes,result.encoder_cached_bytes,[...tiles])
    assert.equal(result.vae_tiles,9)
    assert.equal(result.vae_workspace_pixels,1456*1456)
    assert(tiles.size>1 && result.image_weights_reused)
    assert(result.encoder_evicted_bytes>0 && result.encoder_cached_bytes>0 && result.encoder_cached_bytes<before)
    const png = async path=>{
      const response = await fetch(base+path)
      assert.equal(response.status,200,path)
      return Buffer.from(await response.arrayBuffer())
    }
    const original = await png(result.image)
    assert.equal(original.readUInt32BE(16),4096)
    assert.equal(original.readUInt32BE(20),4096)
    assert(original.equals(await png('/v1/gallery/media/'+large.id+'.png')))
    assert.equal((await png('/v1/gallery/thumb/'+large.id+'.png')).readUInt32BE(16),384)
    assert(quality.equals(await render('quality',false)))
    assert.equal((await call('/health')).encoder_resident_bytes,before)
    console.log('Full-resolution PNG, thumbnail, cache refill and repeat small render passed.')
    // Resize a small upload to the output canvas. This exercises the tiled
    // input encoder without increasing the upload limit.
    const init = {...input,mode:'quality',init_png:reference,denoise:0.5,width:2064,height:2048,steps:1}
    const stop = await call('/v1/images',init,202)
    await waitFor(stop.id,j=>j.progress.phase==='encoding' && j.progress.total===4)
    await waitFor(stop.id,j=>j.progress.phase==='decoding' && j.progress.total===4)
    await cancel(stop,202)
    await waitFor(stop.id,j=>j.state==='cancelled')
    assert.equal((await fetch(base+'/v1/images/'+stop.id+'.png')).status,404)
    const retry = await call('/v1/images',init,202)
    const edited = await waitFor(retry.id,j=>j.state==='complete')
    assert.equal(edited.vae_tiles,4)
    assert.equal(edited.width,2064)
    assert.equal(edited.height,2048)
    console.log('Tiled input encoding, cancellation during decode and retry passed.')
  }
  assert(quality.equals(await render('quality',false)))
  assert(speed.equals(await render('speed',true)))
  await call('/v1/sleep',{})
  assert.equal((await call('/health')).resident_bytes,0)
  await call('/v1/images',{prompt:'Paused'},409)
  assert.equal((await call('/v1/wake',{mode:'speed'})).mode,'speed')
  assert(speed.equals(await render('speed',false)))
  await call('/v1/unload',{})
  const idle = await call('/health')
  assert(!idle.sleeping && !idle.busy && !idle.resident_bytes)
  console.log('Preload, mode changes, repeat PNGs, sleep, wake and unload passed.')
} finally {
  proc.kill('SIGTERM')
  await ended
  clearTimeout(deadline)
  rmSync(cwd,{recursive:true,force:true})
}

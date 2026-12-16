// SPDX-License-Identifier: Apache-2.0
// Exercise the real executable in an otherwise empty directory, with no GPU.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdirSync, copyFileSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { request } from 'node:http'
import { createConnection } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const cwd = mkdtempSync(join(tmpdir(), 'xe-studio-'))
const binary = join(cwd,'xe-imagen')
copyFileSync(process.argv[2],binary)
writeFileSync(join(cwd,'manifest.json'),'{}')
const abandoned = join(cwd,'outputs','.request-'+'a'.repeat(32))
mkdirSync(abandoned, {recursive:true})
const proc = spawn(binary,['serve','--manifest','manifest.json','--port','0'],
  { cwd, env:{...process.env,PATH:''}, stdio:['ignore','pipe','inherit'] })
const ended = once(proc,'exit')
const deadline = setTimeout(()=>proc.kill('SIGKILL'),15000)
try {
  const [line] = await Promise.race([once(proc.stdout,'data'),ended])
  const base = String(line).match(/http:\/\/127\.0\.0\.1:\d+/)[0]
  async function call(path, status, body, headers={}) {
    const data = body === undefined ? undefined : typeof body === 'string' ? body : JSON.stringify(body)
    const result = await new Promise((resolve,reject) => {
      const conn=request(base+path,{method:data===undefined?'GET':'POST',agent:false,
        headers:{'Content-Type':'application/json',...headers}},res=>{
        let text=''
        res.setEncoding('utf8')
        res.on('data',chunk=>text+=chunk)
        res.on('end',()=>resolve({code:res.statusCode,text,headers:res.headers}))
      })
      conn.on('error',reject)
      conn.end(data)
    })
    assert.equal(result.code,status,path+' '+result.text.slice(0,200))
    assert.equal(result.headers['x-content-type-options'],'nosniff')
    assert.equal(result.headers['cache-control'],'no-store',path)
    assert.match(result.headers['content-security-policy'],/frame-ancestors 'none'/)
    return result.text
  }
  const index = await call('/',200)
  assert.match(index,/XE Imagen/)
  for (const path of ['/layout','/gallery']) assert.equal(await call(path,200),index)
  const assets = [...index.matchAll(/(?:src|href)="(\/assets\/[^"]+)"/g)]
  assert(assets.length>=2)
  for(const [,url] of assets) assert((await call(url,200)).length>100)
  assert.match(await call('/licenses/vue.txt',200),/MIT/)
  for(const path of ['/assets/missing.js','/manifest.json','/@embedded/ideogram_dit.spv','/v1/images/abc.png'])
    await call(path,404)
  const options = JSON.parse(await call('/v1/options',200))
  assert.equal(options.magic_prompt,false)
  assert.deepEqual(options.models, ["ideogram"])
  assert.deepEqual(Object.keys(options.model_profiles), options.models)
  const baseModel = options.model_profiles.ideogram
  assert.deepEqual(baseModel.samplers, options.samplers)
  assert.deepEqual(baseModel.schedulers, options.schedulers)
  assert.equal(baseModel.steps, 12)
  assert.equal(baseModel.max_references, 16)
  assert.equal(baseModel.caption, 'layout')
  assert.equal(baseModel.layout, 'native')
  for (const body of [{ structured: {} }, { prompt: 'x', reference_png: 'x' }, { prompt: 'x', init_png: 'x' }])
    await call('/v1/images', 400, { ...body, model: 'anima' })
  await call('/v1/expand', 400, { model: 'anima', prompt: 'x' })
  // Optional discovery requires all roles and the additional tokenizer.
  const optional = { model_type: 'anima-turbo-1.2b', components: {} }
  for (const role of ['encoder', 'dit', 'vae']) {
    optional.components[role] = [{ path: role }]
    writeFileSync(join(cwd, role), '')
  }
  writeFileSync(join(cwd, 'anima-turbo.json'), JSON.stringify(optional))
  assert.deepEqual(JSON.parse(await call('/v1/options',200)).models, ['ideogram'])
  mkdirSync(join(cwd, 'tokenizer'), {recursive:true})
  writeFileSync(join(cwd, 'tokenizer', 't5.json'), '')
  const profile = JSON.parse(await call('/v1/options',200)).model_profiles.anima
  assert.equal(profile.layout, 'none')
  assert.equal(profile.caption, 'none')
  assert.equal(profile.max_references, 0)
  assert.equal(profile.speed_precision, 'BF16 + INT8')
  assert.equal(profile.steps, 10)
  const discovered = async () => JSON.parse(await call('/v1/options',200)).models
  assert.deepEqual(await discovered(), ['ideogram','anima'])
  rmSync(join(cwd,'tokenizer','t5.json'))
  assert.deepEqual(await discovered(), ['ideogram'])
  writeFileSync(join(cwd,'tokenizer','t5.json'), '')
  assert.deepEqual(await discovered(), ['ideogram','anima'])
  writeFileSync(join(cwd,'anima-turbo.json'), '{}')
  assert.deepEqual(await discovered(), ['ideogram'])
  writeFileSync(join(cwd,'anima-turbo.json'), JSON.stringify(optional))
  assert.deepEqual(await discovered(), ['ideogram','anima'])
  rmSync(join(cwd, 'anima-turbo.json'))
  assert.deepEqual(await discovered(), ['ideogram'])
  assert(baseModel.guidance && baseModel.adaptive_cache)
  for (const model of ['missing', null, 2, 'flux3\0other']) {
    await call('/v1/load',400,{mode:'speed',model})
    await call('/v1/images',400,{prompt:'test',model})
  }
  assert.equal(options.grounding,true)
  assert(options.relationships.includes('Worn on head'))
  const link={scene:'Rain',subject:'Hat',target:'Man',relationship:'Worn on head',palette:['#CC00CC']}
  for (const bad of [{},{target:''},{subject:'<|image_pad|>'},{relationship:'unknown'},
    {palette:['red']},{palette:[23]},{scene:'a'.repeat(4097)},{target:null},{seed:'1'}]) {
    await call('/v1/relate',400,Object.keys(bad).length ? {...link,...bad} : {})
  }
  assert(options.samplers.includes('euler') && options.schedulers.includes('ideogram4'))
  await call('/',403,undefined,{Host:'example.org'})
  await call('/v1/images',403,{}, {Origin:'http://example.org'})
  await call('/v1/images',415,{}, {'Content-Type':'text/plain'})
  await call('/v1/expand',400,{prompt:'A'})
  for(const body of [{},{reference_png:[]},{reference_png:'x',targets:[1]},{reference_png:'x',prompt:'invalid'}]) await call('/v1/ground',400,body)
  await call('/v1/images',400,'')
  for (const [path,limit] of [['/v1/unload',1024], ['/v1/queue/clear',1024],
    ['/v1/gallery/update',16384], ['/v1/gallery/search',16384], ['/v1/relate',16384]])
    await call(path,413,'x',{'Content-Length':String(limit+1)})
  await call('/v1/unload',200,{}, {'Content-Type':'application/json \t; charset=utf-8'})
  for (const input of ['{"a":1,"a":2}', '['.repeat(33)+']'.repeat(33), '['+'0,'.repeat(65535)+'0]'])
    await call('/v1/images',400,input)
  await call('/v1/images',413,'x',{'Content-Length':String(16*1024*1024+1)})
  for(const bad of ['{','{"prompt":"A","prompt":"B"}',{}, {prompt:' '},{prompt:'x',structured:{}},
    {prompt:'x',cfg:2,negative:'<|im_start|>user'}, {prompt:'x',cfg:2,negative:42},
    {prompt:'x',mode:'turbo'}, {prompt:'x',seed:'18446744073709551616'}, {prompt:'x',seed:-1},
    {prompt:'x',reference_png:[]},{prompt:'x',reference_png:'broken'}, {prompt:'x',steps:-1},
    {prompt:'x',cache_threshold:0.1},{prompt:'x',mode:'speed',cache_threshold:1.5},
    {prompt:'x',mode:'speed',cache_threshold:0.1,sampler:'heun'},
    {structured:{width:512,height:512},width:640}]) await call('/v1/images',400,bad)
  for(const field of ['prompt_file','name','reference','init','noise_mask','mask','magic_lora','magic_dflash'])
    await call('/v1/images',400,{prompt:'x',[field]:'path'})
  await call('/v1/unload',400,{force:true})
  await call('/v1/unload',200,{})
  const healthState = async () => JSON.parse(await call('/health',200))
  const idle = await healthState()
  assert.ok(['verified','experimental','unsupported'].includes(idle.support_tier))
  assert.ok(idle.support_reason.length)
  const queue = JSON.parse(await call("/v1/queue",200))
  assert.equal(queue.gallery.semantic,false)
  delete queue.gallery
  assert.deepEqual(queue,{capacity:16,waiting_for_gpu:false,running:null,pending:[],recent:[]})
  await call("/v1/queue/clear",400,{force:true})
  await call("/v1/queue/clear",200,{})
  await call("/v1/images/"+"a".repeat(32)+"/cancel",404,{})
  for(const batch of [0,-1,17,1.5,"2"]) await call("/v1/images",400,{prompt:"Test",batch})
  assert.equal(idle.status,'ok')
  assert.equal(idle.busy,false)
  assert.equal(idle.resident_bytes,0)
  assert.equal(idle.mode,'none')
  assert.equal(idle.sleeping,false)
  assert.equal(options.persistent,true)
  for(const body of [{},{mode:'turbo'},{mode:'quality',file:'x'}]) await call('/v1/load',400,body)
  await call('/v1/sleep',400,{force:true})
  await call('/v1/sleep',200,{})
  await call('/v1/sleep',200,{})
  await call('/v1/unload',200,{})
  assert.equal((await healthState()).sleeping,true)
  await call('/v1/load',409,{mode:'speed'})
  await call('/v1/images',409,{prompt:'A'})
  await call('/v1/expand',409,{prompt:'A'})
  await call('/v1/relate',409,link)
  await call('/v1/ground',409,{reference_png:'x'})
  await call('/v1/wake',400,{mode:'bad'})
  assert.equal((await healthState()).sleeping,true)
  await call('/v1/wake',200,{})
  assert.equal((await healthState()).sleeping,false)
  // Invalid model metadata must fail before opening the GPU and leave the API usable.
  await call('/v1/load',503,{mode:'quality'})
  const failed = await healthState()
  assert(failed.last_error && !failed.busy && !failed.resident_bytes)
  assert.deepEqual(readdirSync(join(cwd,'outputs')).filter(f=>!f.startsWith('gallery')),[])
  // Drive the same connection loop as xe-serve, including read-ahead when
  // two complete requests arrive in a single packet.
  const { host, hostname, port } = new URL(base)
  const open = async () => {
    const socket = createConnection({host:hostname, port})
    await once(socket,'connect')
    socket.setTimeout(3000,()=>socket.destroy(new Error('HTTP response timed out')))
    return socket
  }
  async function exchange(data) {
    const socket = await open()
    socket.write(data)
    let reply = ''
    for await (const chunk of socket) reply += chunk.toString()
    return reply
  }
  const health = 'GET /health?check=1 HTTP/1.1\r\nHost: ' + host + '\r\nConnection: close\r\n\r\n'
  const unload = 'POST /v1/unload HTTP/1.1\r\nHost: ' + host + '\r\nContent-Type: application/json\r\n'
  const reply = await exchange(unload + 'Content-Length: 2\r\n\r\n{}' + health)
  assert.equal(reply.match(/HTTP\/1\.1 200 OK/g)?.length,2)
  assert.match(reply,/Connection: keep-alive[\s\S]*"released"[\s\S]*Connection: close[\s\S]*"busy":false/)
  const expect = await open()
  expect.write(unload + 'Content-Length: 2\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n')
  let result = ''
  for await (const chunk of expect) {
    result += chunk.toString()
    if (result === 'HTTP/1.1 100 Continue\r\n\r\n') expect.write('{}')
  }
  assert.match(result,/100 Continue\r\n\r\nHTTP\/1\.1 200 OK/)
  for (const [extra,code] of [
    ['Expect: 100-continue\r\nExpect: 100-continue',400],
    ['Host: '+host,400], ['Origin: http://'+host+'\r\norigin: http://'+host,400],
    ['Content-Length: 2\r\nContent-Length: 2',400], ['Content-Length: -1',400],
    ['Content-Type: application/json',400], ['Transfer-Encoding: chunked',411],
    ['Connection: close',411], ['X-Test: '+'a'.repeat(16384),413]
  ]) {
    const response = await exchange(unload + extra + '\r\n\r\n')
    assert.equal(response.split(' ')[1],String(code))
  }
  for (const line of [' GET /health HTTP/1.1','GET  /health HTTP/1.1','GET /health HTTP/1.1 '])
    assert.equal((await exchange(line+'\r\nHost: '+host+'\r\nConnection: close\r\n\r\n')).split(' ')[1],'400')
  const empty = await exchange(unload + 'Content-Length: 0\r\nConnection: close\r\n\r\n')
  assert.equal(empty.split(' ')[1], '400')
  // More idle sockets than worker threads must still allow new requests.
  const idleSockets = []
  for (let i = 0; i < 40; ++i) {
    const socket = await open()
    socket.write(health.replace('close','keep-alive'))
    const [chunk] = await once(socket,'data')
    assert.match(chunk.toString(), /^HTTP\/1.1 200/)
    idleSockets.push(socket)
  }
  await call('/health',200)
  for (const socket of idleSockets) {
    socket.write(health)
    let reply = ''
    for await (const chunk of socket) reply += chunk.toString()
    assert.match(reply,/HTTP\/1.1 200/)
  }
  const waiting = await open()
  waiting.write(unload + 'Content-Length: 2\r\n\r\n{')
  await Promise.all(Array.from({length:8},()=>call('/health',200)))
  // A partial upload must not delay SIGTERM or block other clients.
  waiting.on('error',e=>assert.equal(e.code,'ECONNRESET'))
  const start = Date.now()
  proc.kill('SIGTERM')
  assert.equal((await ended)[0],0)
  assert(Date.now()-start < 2500)
  waiting.destroy()
} finally {
  clearTimeout(deadline)
  if(proc.exitCode===null && proc.signalCode===null) proc.kill('SIGKILL')
  rmSync(cwd,{recursive:true,force:true})
}

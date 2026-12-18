// SPDX-License-Identifier: Apache-2.0
// Test the native gallery across restarts without weights, GPU or browser.
import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { once } from 'node:events'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, existsSync } from 'node:fs'
import { DatabaseSync } from 'node:sqlite'
import { renameSync, symlinkSync, unlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const cwd = mkdtempSync(join(tmpdir(), 'xe-gallery-'))
const id = 'a'.repeat(32),
  ref = 'ref-' + id
const dir = join(cwd, 'outputs', id)
const png =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
mkdirSync(dir, { recursive: true })
writeFileSync(join(cwd, 'manifest.json'), '{}')
writeFileSync(join(dir, '0-image.png'), Buffer.from(png, 'base64'))
writeFileSync(
  join(dir, '0-image.json'),
  '{"prompt":"A book","width":512,"height":512,"reference":[],"seed":18446744073709551615,"render_mode":"speed"}'
)
const search = process.argv.includes('--search')
async function run(test) {
  const child = spawn(process.argv[2], ['serve', '--manifest', 'manifest.json', '--port', '0',
    ...(search ? ['--gallery-models', cwd] : [])], {
    cwd,
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  const ended = once(child, 'exit')
  const timer = setTimeout(() => child.kill('SIGKILL'), 15000)
  try {
    const [line] = await Promise.race([once(child.stdout, 'data'), ended])
    const base = String(line).match(/http:\/\/127\.0\.0\.1:\d+/)[0] + '/v1/gallery'
    await test(async (path = '', data, status = 200) => {
      const r = await fetch(
        base + path,
        data
          ? {
              headers: { 'Content-Type': 'application/json' },
              method: 'POST',
              body: JSON.stringify(data),
            }
          : {}
      )
      assert.equal(r.status, status, path)
      const render = status === 200 && (path.startsWith('/media/') || path.startsWith('/thumb/'))
      assert.equal(
        r.headers.get('cache-control'),
        render ? 'private, max-age=604800, immutable' : 'no-store',
        path
      )
      if (r.headers.get('content-type') === 'image/png') return Buffer.from(await r.arrayBuffer())
      return r.json()
    })
  } finally {
    child.kill()
    const [exit, signal] = await ended
    clearTimeout(timer)
    assert.equal(exit, 0, 'gallery server failed on shutdown: ' + signal)
  }
}
try {
  if (search) {
    // Invalid weights must fail verification in the actual search worker.
    // Studio itself must keep serving the gallery with search disabled.
    writeFileSync(join(cwd, 'embeddinggemma-2-BF16.gguf'), 'invalid')
    const result = spawnSync(process.argv[2], ['gallery-worker', cwd, 'cpu'], {encoding:'utf8',timeout:10000})
    assert.equal(result.status, 1)
    assert.match(result.stderr, /EmbeddingGemma 2 checksum mismatch/)
    assert.doesNotMatch(result.stderr, /Sanitizer|runtime error:/)
  }
  await run(async (call) => {
    const g = await call()
    assert.equal(g.images.length, 1)
    assert.equal(g.images[0].recipe.seed, '18446744073709551615')
    assert.deepEqual(await call('/media/' + id + '.png'), Buffer.from(png, 'base64'))
    assert.ok((await call('/thumb/' + id + '.png')).length)
    await call('/media/invalid.png', undefined, 404)
    await call('/reference', { id: '../test', png, name: 'x' }, 400)
    await call('/reference', { id: ref, png: 'invalid', name: 'x' }, 400)
    const truncated = Buffer.from(png,'base64').subarray(0,33).toString('base64')
    for (const bad of [truncated, png.slice(0,-2)+'J='])
      await call('/reference', { id: ref, png: bad, name: 'x' }, 400)
    assert(!existsSync(join(cwd,'outputs','gallery-files','upload.tmp.png')))
    const upload = await call('/reference', { id: ref, png, name: 'example' })
    assert.equal(upload.width, 1)
    assert.deepEqual(await call('/reference', { id: ref, png, name: 'again' }), upload)
    assert.deepEqual(await call('/references/' + ref + '.png'), Buffer.from(png, 'base64'))
    await Promise.all(Array.from({ length: 8 }, async () => {
      assert.deepEqual(await call('/references/' + ref + '.png'), Buffer.from(png, 'base64'))
      assert.equal((await call()).images.length, 1)
    }))
    await call('/update', { id, changes: { rating: 6 } }, 400)
    await call('/update', { id, changes: { id: 'b' } }, 400)
    await Promise.all(
      [{ rating: 4 }, { keywords: ['lake'] }, { favorite: true }].map((changes) =>
        call('/update', { id, changes })
      )
    )
    for (const changes of [{detections:[{bbox:[1,2,3,1001]}]}, {detections:[{bbox:[0,1,2,3],unknown:1}]}])
      await call('/update',{id,changes},400)
    for (const bad of [{unknown:true},{layoutEdit:{}},{layout:{elements:[{type:'obj',desc:'',text:'',
      bbox:[0,0,1,1],color_palette:[32]}]}}])
      await call('/migrate',{id,recipe:{...g.images[0].recipe,...bad},changes:{}},400)
    await call('/migrate', {
      id,
      recipe: { ...g.images[0].recipe, referenceIds: [ref] },
      changes: { rating: 1 },
    })
    assert.notEqual((await call()).revision, g.revision)
    await call('/search', { query: 'ein Buch' }, 400)
  })
  await run(async (call) => {
    const g = await call()
    assert.equal(g.images.length, 1)
    assert.equal(g.images[0].rating, 4)
    assert.equal(g.images[0].favorite, true)
    assert.deepEqual(g.images[0].keywords, ['lake'])
    assert.equal(g.references.length, 1)
    await call('/remove-reference', { id: ref }, 400)
    // Older tabs promised to keep the files. Require explicit confirmation.
    await call('/remove', { id }, 400)
    assert(existsSync(join(dir,'0-image.png')))
    const elsewhere = join(cwd,'elsewhere')
    renameSync(dir, elsewhere)
    symlinkSync(elsewhere,dir)
    await call('/remove', { id, permanent: true }, 400)
    assert(existsSync(join(elsewhere,'0-image.png')))
    unlinkSync(dir)
    renameSync(elsewhere,dir)
    for (const name of ['report.json','studio.json','0-image-raw.png','caption.json','pass-0.txt','pass-1.txt'])
      writeFileSync(join(dir,name),'fixture')
    await call('/remove', { id, permanent: true })
    assert(!existsSync(dir))
    assert.equal((await call()).images.length,0)
    assert.equal((await call()).references.length,1)
    assert(!existsSync(join(cwd,'outputs','gallery-files',id+'.thumb.png')))
    await call('/media/' + id + '.png', undefined, 404)
    await call('/thumb/' + id + '.png', undefined, 404)
    await call('/remove-reference', { id: ref })
    await call('/references/' + ref + '.png', undefined, 404)
  })
  await run(async (call) => {
    assert.equal((await call()).images.length, 0)
    assert.equal((await call()).references.length, 0)
    assert(!existsSync(dir))
  })
  const db = new DatabaseSync(join(cwd,'outputs','gallery.sqlite'))
  assert.equal(db.prepare('SELECT count(*) n FROM images').get().n,0)
  const legacy = 'b'.repeat(32), interrupted = 'c'.repeat(32)
  for(const [key,hidden] of [[legacy,1],[interrupted,2]]){
    const folder=join(cwd,'outputs',key)
    mkdirSync(folder)
    writeFileSync(join(folder,'0-image.png'),Buffer.from(png,'base64'))
    writeFileSync(join(folder,'report.json'),'{}')
    writeFileSync(join(folder,'private-note.txt'),'keep')
    db.prepare("INSERT INTO images(id,data,hidden) VALUES(?, '{}', ?)").run(key,hidden)
  }
  db.close()
  await run(async(call)=>{
    assert.equal((await call()).images.length,0)
    for(const name of ['0-image.png','report.json']){
      assert(existsSync(join(cwd,'outputs',legacy,name)))
      assert(!existsSync(join(cwd,'outputs',interrupted,name)))
    }
    assert(existsSync(join(cwd,'outputs',interrupted,'private-note.txt')))
  })
} finally {
  rmSync(cwd, { recursive: true, force: true })
}

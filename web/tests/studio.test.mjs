// SPDX-License-Identifier: Apache-2.0
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { chromium } from 'playwright-core'

const png = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
  'base64'
)

// No server, network or GPU is needed. Render the production bundle at a loopback origin.
async function fixture(t, profiles = {}, hasTouch = false) {
  const b = await chromium.launch({ args: ['--disable-gpu'] })
  t.after(() => b.close())
  const p = await b.newPage({ hasTouch, viewport: { width: 1440, height: 910 } })
  p.setDefaultTimeout(4500)
  const memory = {
    sleeping: false,
    mode: 'none',
    resident_bytes: 0,
    image_resident_bytes: 0,
    encoder_resident_bytes: 0,
    magic_resident_bytes: 0,
    busy: false,
    isolated: true,
  }
  let ticks = 0,
    hold = false
  const records = new Map(),
    references = new Map(),
    recipes = new Map()
  let revision = 0
  const active = [],
    recent = []
  const jobs = [],
    errors = []
  p.on('pageerror', (e) => errors.push(String(e)))
  await p.route('**/*', async (r) => {
    const path = new URL(r.request().url()).pathname
    if (path === '/v1/gallery')
      return r.fulfill({
        json: {
          revision: String(revision),
          semantic: true,
          indexed: records.size,
          failed: 0,
          images: [...records.values()],
          references: [...references.values()],
        },
      })
    if (path.startsWith('/v1/gallery/') && r.request().method() === 'POST') {
      const { id, name, png: base64, changes } = r.request().postDataJSON()
      if (path.endsWith('/search'))
        return r.fulfill({
          json: { results: [...records.keys()].map((id, i) => ({ id, score: 1 / (1 + i) })) },
        })
      revision++
      if (path.endsWith('/reference')) {
        const row = {
          id,
          name,
          width: Buffer.from(base64, 'base64').readUInt32BE(16),
          height: Buffer.from(base64, 'base64').readUInt32BE(20),
          bytes: Buffer.from(base64, 'base64').length,
          created: Date.now(),
        }
        references.set(id, row)
        return r.fulfill({ json: row })
      }
      if (path.endsWith('/remove-reference')) references.delete(id)
      if (path.endsWith('/remove')) {
        assert.equal(r.request().postDataJSON().permanent, true)
        records.delete(id)
      }
      if (changes) Object.assign(records.get(id), changes)
      return r.fulfill({ json: { ok: true } })
    }
    if (path === '/health') return r.fulfill({ json: memory })
    if (['/v1/load', '/v1/wake', '/v1/unload', '/v1/sleep'].includes(path)) {
      const mode = r.request().postDataJSON().mode || 'none'
      memory.sleeping = path === '/v1/sleep'
      memory.mode = mode
      memory.image_resident_bytes = memory.resident_bytes = mode === 'none' ? 0 : 16 * 1024 ** 3
      return r.fulfill({ json: memory })
    }
    if (path === '/v1/options')
      return r.fulfill({
        json: {
          magic_prompt: true,
          models: ['ideogram', 'flux3', ...Object.keys(profiles)],
          model_profiles: profiles,
          grounding: true,
          relationships: ['Worn on head', 'Held by'],
          persistent: true,
          samplers: ['euler', 'heun'],
          schedulers: ['ideogram4', 'custom'],
        },
      })
    if (path === '/v1/ground') {
      const data = r.request().postDataJSON()
      assert.deepEqual(data.targets, ['Orange square'])
      assert(data.reference_png)
      return r.fulfill({
        status: 202,
        json: { mode: 'ground', state: 'running', id: 'ground', seed: '42' },
      })
    }
    if (path === '/v1/images/ground')
      return r.fulfill({
        json: {
          mode: 'ground',
          state: 'complete',
          id: 'ground',
          elapsed_s: 1,
          regions: [{ index: 0, bbox: [125, 125, 375, 375] }],
        },
      })
    if (path === '/v1/expand')
      return r.fulfill({ status: 202, json: { mode: 'magic', state: 'running', id: 'magic' } })
    if (path === '/v1/images/magic')
      return r.fulfill({
        json: {
          id: 'magic',
          mode: 'magic',
          state: 'complete',
          passes: [
            { decode_steps: 40, decode_ms: 800 },
            { decode_steps: 20, decode_ms: 400 },
          ],
          render_s: 2,
          caption: '{"high_level_description":"Sunset"}',
          elapsed_s: 1,
        },
      })
    if (path === '/v1/queue') {
      if (active.length && !hold && ++ticks >= 2) {
        const job = active.shift()
        job.state = 'complete'
        job.image = '/v1/images/' + job.id + '.png'
        records.set(job.id, {
          id: job.id,
          created: Date.now() / 1000,
          bytes: png.length,
          recipe: recipes.get(job.id),
          generationTime: 1,
          keywords: [],
          pinned: false,
          favorite: false,
          rating: 0,
        })
        revision++
        recent.unshift(job)
        ticks = 0
      }
      const [running = null, ...pending] = active
      if (running) running.state = 'running'
      return r.fulfill({
        json: {
          gallery: { revision: String(revision), semantic: true, indexed: records.size, failed: 0 },
          capacity: 16,
          running,
          recent,
          pending: pending.map((j, i) => ({ ...j, position: i + 1 })),
        },
      })
    }
    if (path === '/v1/queue/clear' || path.endsWith('/cancel')) {
      const removed = path.endsWith('/clear')
        ? active.splice(1)
        : active.splice(
            active.findIndex((job) => job.id === path.split('/')[3]),
            1
          )
      for (const job of removed) {
        job.state = 'cancelled'
        recent.unshift(job)
      }
      return r.fulfill({ json: { cancelled: removed.length } })
    }
    if (path === '/v1/images') {
      const data = r.request().postDataJSON()
      const studio = data.studio
      delete data.studio
      const batch = []
      for (let i = 0; i < (data.batch || 1); i++) {
        const id = String(jobs.length)
        const seed = String(BigInt.asUintN(64, BigInt(data.seed) + BigInt(i)))
        recipes.set(id, { ...studio, seed })
        jobs.push({ ...data, seed })
        const row = {
          id,
          seed,
          mode: data.mode,
          prompt: data.prompt,
          width: data.width,
          height: data.height,
          state: 'queued',
          progress: { phase: 'sampling', step: 4, total: 12, pass: 0 },
          elapsed_s: 2,
          render_s: 1,
        }
        active.push(row)
        batch.push(row)
      }
      return r.fulfill({ status: 202, json: batch.length === 1 ? batch[0] : { jobs: batch } })
    }
    if (path.endsWith('.png')) return r.fulfill({ contentType: 'image/png', body: png })
    if (path.startsWith('/v1/images/')) {
      const id = path.split('/').pop()
      return r.fulfill({ json: [...active, ...recent].find((j) => j.id === id) })
    }
    if (/^\/assets\/[\w-]+\.(js|css)$/.test(path)) return r.fulfill({ path: 'dist' + path })
    return r.fulfill({ contentType: 'text/html', body: await readFile('dist/index.html') })
  })
  await p.goto('http://127.0.0.1:8147/')
  await p.waitForSelector('#run:enabled')
  return {
    p,
    jobs,
    errors,
    active,
    recent,
    pause: (value) => {
      hold = value
    },
  }
}
function waitForResults(p, count) {
  return p.waitForFunction(n => Number(document.querySelector('nav a[href="/gallery"] span')?.textContent) === n, count)
}

test('adaptive reuse preserves the sampling controls and only applies to compatible Speed jobs', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.click('.modes button:last-child')
  assert.equal(await p.inputValue('#adaptive-cache'), '0')
  await p.selectOption('#adaptive-cache', '0.081')
  await p.selectOption('#scheduler', 'custom')
  assert(await p.isDisabled('#adaptive-cache'))
  await p.selectOption('#scheduler', 'ideogram4')
  assert.equal(await p.inputValue('#adaptive-cache'), '0.081')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].cache_threshold, 0.081)
  assert.equal(jobs[0].steps, 12)
  assert.equal(jobs[0].sampler, 'euler')
  assert.equal(jobs[0].scheduler, 'ideogram4')
  await p.reload()
  await p.waitForSelector('#run:enabled')
  assert.equal(await p.inputValue('#adaptive-cache'), '0.081')
  await p.click('.modes button:first-child')
  await p.click('#run')
  await waitForResults(p, 2)
  assert.equal(jobs.length, 2)
  assert(!('cache_threshold' in jobs[1]))
  assert.deepEqual(errors, [])
})

test('draw, resize, edit, reorder and undo, then render and reuse exactly', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.getByText('Layout tools', { exact: true }).click()
  assert.equal(await p.locator('footer.ed-toolbar,.json-dialog').count(), 0)
  assert.equal(await p.getByText('Export JSON', { exact: true }).count(), 1)
  await p.click('.ed-toolbar summary')
  await p.locator('.ed-toolbar').getByText('New', { exact: true }).click()
  await p.locator('.ed-tools button').nth(1).click()
  const box = await p.locator('.paper').boundingBox()
  const point = (x, y) => p.mouse.move(box.x + box.width * x, box.y + box.height * y)
  await point(0.8, 0.3)
  await p.mouse.down()
  await point(0.1, 0.1)
  await p.mouse.up()
  const exact = p.getByLabel('Exact text')
  await exact.fill('NORTH')
  await exact.blur()
  const corner = await p.locator('[data-handle="se"]').boundingBox()
  await p.getByText('Done', { exact: true }).click()
  await p.mouse.move(corner.x + 5, corner.y + 5)
  await p.mouse.down()
  await point(0.9, 0.4)
  await p.mouse.up()
  await p.click('[title="Duplicate region"]')
  await p.click('[title="Move earlier"]')
  await p.click('[title="Undo"]')
  await p.click('[title="Undo"]')
  assert.equal(await p.locator('.box').count(), 1)

  await p.fill('#prompt', 'A title on a blue sky')
  await p.fill('#seed', '18446744073709551615')
  await p.click('.modes button:last-child')
  await p.selectOption('#scheduler', 'custom')
  await p.fill('#sigmas', '1, 0.6, 0')
  await p.click('#run')
  await p.waitForSelector('#image')
  const req = jobs[0]
  assert.equal(req.mode, 'speed')
  assert.equal(req.steps, 2)
  assert.equal(req.structured.elements[0].text, 'NORTH')
  assert.ok(
    req.structured.elements[0].bbox.every((n, i) => Math.abs(n - [100, 100, 400, 900][i]) < 6)
  )
  assert.ok(!('prompt' in req))
  await p.click('a[href="/gallery"]')
  assert.equal(await p.locator('.desk-gallery-grid button').count(), 1)
  assert.equal(await p.locator('.desk-card-image').innerText(), '')
  assert.equal(await p.getByText('Favorites', { exact: true }).count(), 0)
  await p.click('.desk-card-image')
  await p.click('.desk-viewer .star:nth-of-type(4)')
  await p.keyboard.press('Escape')
  await p.waitForSelector('.desk-card-rating')
  assert.equal(await p.locator('.desk-card-rating').innerText(), '★★★★')
  await p.reload()
  await p.waitForSelector('.desk-card-rating')
  assert.equal(await p.locator('.desk-card-rating').innerText(), '★★★★')
  await p.getByLabel('Minimum rating').selectOption('5')
  await p.getByText('No images in this view').waitFor()
  await p.getByLabel('Minimum rating').selectOption('4')
  await p.click('.desk-card-image')
  assert.equal(await p.getByText('Favorite', { exact: true }).count(), 0)
  await p.getByText('Delete image', { exact: true }).click()
  await p.locator('.remove-dialog').getByText('Cancel').click()
  await p.click('[data-image-action=reuse]')
  assert.equal(await p.inputValue('#seed'), req.seed)
  await p.click('#run')
  await waitForResults(p, 2)
  assert.deepEqual(jobs[1], req)
  assert.deepEqual(errors, [])
})
test('reference ordering, init, snapback, 64-bit batch and clear pending', async (t) => {
  const { p, jobs, errors, active, pause } = await fixture(t)
  await p.setInputFiles(
    'input[type=file]',
    ['first.png', 'second.png'].map((name) => ({ name, mimeType: 'image/png', buffer: png }))
  )
  await p.waitForFunction(
    () => document.querySelectorAll('.desk-reference-picture img').length === 2
  )
  await p.click('[title="Move earlier"]:enabled')
  assert.match(await p.locator('.desk-reference-picture').first().getAttribute('title'), /second/)
  const denoise = p.getByLabel('Denoise', { exact: true })
  const start = p.getByLabel('Start from Picture 1')
  assert(await denoise.isDisabled())
  await start.check()
  await denoise.fill('0.45')
  await start.uncheck()
  assert.equal(await denoise.inputValue(), '1')
  assert(await denoise.isDisabled())
  await start.check()
  await denoise.fill('0.6')
  await p.getByLabel('Pixel snapback').check()
  await p.fill('#seed', '18446744073709551615')
  await p.fill('.batch-field input', '2')
  await p.click('#run')
  await waitForResults(p, 2)
  assert.deepEqual(
    jobs.map((j) => j.seed),
    ['18446744073709551615', '0']
  )
  assert.equal(jobs[0].reference_png.length, 1)
  assert.equal(jobs[0].init_png, png.toString('base64'))
  assert.ok(jobs[0].snapback)
  assert.equal(jobs[0].denoise, 0.6)
  pause(true)
  await p.click('#run')
  await p.getByText('1 pending').click()
  await p.getByText('Clear pending').click()
  await p.getByText('Clear pending').waitFor({ state: 'hidden' })
  assert.equal(active.length, 1)
  pause(false)
  await p.getByLabel('Close queue').click()
  await waitForResults(p, 3)
  assert.equal(jobs.length, 4)
  await p.getByTitle('Open viewer').click()
  await p.click('.desk-viewer [data-image-action=edit]')
  await p.waitForFunction(() => document.querySelectorAll('.desk-reference-picture').length === 1)
  assert.deepEqual(errors, [])
})
test('desktop and mobile studio, gallery and editor fit their viewport', async (t) => {
  const { p, errors } = await fixture(t)
  for (const width of [340, 390, 800, 1024, 1440]) {
    await p.setViewportSize({ width, height: 830 })
    for (const path of ['/layout', '/gallery', '/']) {
      if (path === '/layout') {
        if (!await p.locator('.paper').count()) await p.getByText('Layout tools').click()
      } else await p.click('a[href="' + path + '"]')
      const overflow = await p.evaluate(() =>
        Array.from(
          document.querySelectorAll(
            'body,.top,.desk-main,.desk-controls,.editor,.desk-action-bar,.ed-stage,.desk-gallery-filters,.desk-gallery-grid,.layers'
          )
        )
          .filter((e) => e.scrollWidth > e.clientWidth + 2)
          .map((e) => e.className)
      )
      assert.deepEqual(overflow, [], width + ' ' + path + ' ' + overflow)
    }
  }
  assert.deepEqual(errors, [])
})

test('Magic Prompt requires review and leaves the original prompt available', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  const original = await p.inputValue('#prompt')
  await p.click('.modes button:last-child')
  const call = p.waitForRequest((r) => r.url().endsWith('/v1/expand'))
  await p.getByRole('button', { name: 'Enhance', exact: true }).click()
  assert.equal((await call).postDataJSON().mode, 'speed')
  await p.waitForSelector('#expanded-prompt')
  assert.equal(await p.inputValue('#prompt'), original)
  assert.match(await p.inputValue('#expanded-prompt'), /Sunset/)
  assert.match(await p.locator('.desk-expansion-dialog[open]').innerText(), /50.0 tokens\/s/)
  assert.match(await p.locator('.desk-expansion-dialog[open]').innerText(), /Speed · INT8 × BF16/)
  await p.fill('#expanded-prompt', 'Edited sunset')
  await p.getByText('Use prompt', { exact: true }).click()
  assert.equal(await p.inputValue('#prompt'), 'Edited sunset')
  await p.click('[title="Previous prompt"]')
  assert.equal(await p.inputValue('#prompt'), original)
  assert.equal(jobs.length, 0)
  assert.deepEqual(errors, [])
})

test('GPU controls keep a sleeping engine idle until explicitly woken', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  const controls = p.locator('.gpu-controls')
  assert.equal(await p.locator('header.top .gpu-controls').count(), 1)
  assert.equal(await p.locator('.desk-controls .gpu-controls').count(), 0)
  await controls.locator('summary').click()
  const press = (name) => controls.getByRole('button', { name, exact: true }).click()
  await press('Load Quality')
  await controls.getByText('Quality · 16.00 GiB').waitFor()
  await press('Unload')
  await controls.getByText('Unloaded').waitFor()
  await press('Sleep')
  await p.waitForSelector('#run:disabled')
  await p.reload()
  await controls.getByText('Sleeping').waitFor()
  await p.locator('#prompt').press('Control+Enter')
  assert.equal(jobs.length, 0)
  await press('Wake')
  await p.waitForSelector('#run:enabled')
  assert.deepEqual(errors, [])
})

test('live server queue, reload, individual cancellation and gallery recovery', async (t) => {
  const { p, active, recent, pause, errors } = await fixture(t)
  pause(true)
  await p.fill('.batch-field input', '4')
  await p.click('#run')
  await p.getByText('3 pending').click()
  await p.waitForSelector('progress[value="4"][max="12"]')
  await p.getByLabel('Remove job 2').click()
  await p.getByText('2 pending').waitFor()
  assert.deepEqual(
    active.map((j) => j.seed),
    ['42', '43', '45']
  )
  await p.reload()
  await p.getByText('2 pending').waitFor()
  for (const width of [340, 390, 800, 1440]) {
    await p.setViewportSize({ width, height: 830 })
    assert(await p.locator('.desk-action-bar').evaluate((e) => e.scrollWidth <= e.clientWidth + 2))
  }
  await p.locator('.desk-action-bar .desk-stop').click()
  await p.getByText('1 pending').waitFor()
  assert.deepEqual(
    recent.map((j) => j.seed),
    ['42', '44']
  )
  assert(recent.every((j) => j.state === 'cancelled'))
  pause(false)
  await waitForResults(p, 2)
  await p.getByTitle('Previous result').click()
  await p.getByTitle('Open viewer').click()
  await p.click('.desk-viewer [data-image-action=reuse]')
  assert.equal(await p.inputValue('#seed'), '43')
  assert.deepEqual(errors, [])
})

test('open a reviewed caption in Layout, edit, resize, reopen and submit', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  const caption = JSON.stringify({
    high_level_description: 'A book cover',
    compositional_deconstruction: {
      background: 'Navy',
      elements: [
        { type: 'text', text: 'ORBIT', desc: 'Headline at the top' },
        { type: 'obj', desc: 'Orange circle near the bottom' },
      ],
    },
  })
  await p.getByLabel('Aspect ratio').selectOption({ label: '16:9' })
  await p.locator('#resolution').press('ArrowRight')
  assert.equal(await p.getByLabel('Width', { exact: true }).inputValue(), '1536')
  assert.equal(await p.getByLabel('Height', { exact: true }).inputValue(), '864')
  assert.equal(await p.getByLabel('Aspect ratio').inputValue(), '5')
  await p.getByRole('button', { name: 'Enhance', exact: true }).click()
  await p.fill('#expanded-prompt', caption)
  await p.locator('dialog[open]').getByText('Apply layout', { exact:true }).click()
  await p.waitForSelector('.paper')
  await p.getByText(/Suggested positions/).waitFor()
  assert.equal(await p.locator('.layers button').count(), 2)
  assert.equal(await p.getByLabel('Background').inputValue(), 'Navy')
  await p.locator('.layers button').first().click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'ORBIT')
  await p.getByLabel('Exact text').fill('ORBIT 42')
  await p.getByText('Done', { exact: true }).click()
  await p.locator('#resolution').press('ArrowLeft')
  await p.click('a[href="/"]')
  assert.equal(await p.inputValue('#prompt'), 'A book cover')
  await p.getByText('Set layout aside').click()
  await p.getByText('Resume layout').click()
  await p.reload()
  await p.locator('.layers button').first().click()
  await p.getByLabel('Exact text').waitFor()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'ORBIT 42')
  await p.getByText('Done', { exact: true }).click()
  assert.equal(await p.inputValue('#prompt'), 'A book cover')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].width, 1280)
  assert.equal(jobs[0].height, 720)
  assert.equal(jobs[0].structured.elements[0].text, 'ORBIT 42')
  assert.equal(jobs[0].structured.elements[1].bbox.length, 4)
  assert.deepEqual(errors, [])
})

test('Apply layout imports edited JSON and supports undo', async (t) => {
  const { p, errors } = await fixture(t)
  await p.getByText('Layout tools', { exact: true }).click()
  await p.setInputFiles('input[accept=".json"]', '../tools/imagegen/poster.json')
  await p.waitForSelector('.box')
  await p.getByRole('button', { name: 'Enhance', exact: true }).click()
  await p.fill(
    '#expanded-prompt',
    JSON.stringify({
      high_level_description: 'Sunset',
      compositional_deconstruction: {
        background: 'Gold',
        elements: [{ type: 'obj', desc: 'Cloud' }],
      },
    })
  )
  await p.locator('dialog[open]').getByText('Apply layout', {exact:true}).click()

  await p.waitForSelector('.paper')
  assert.equal(await p.getByLabel('Background').inputValue(), 'Gold')
  assert.equal(await p.locator('.box').count(), 1)
  await p.click('[title="Undo"]')
  assert.equal(await p.locator('.box').count(), 3)
  await p.click('[title="Redo"]')
  assert.equal(await p.locator('.box').count(), 1)
  assert.deepEqual(errors, [])
})

test('JSON import keeps the last layout on invalid JSON', async (t) => {
  const { p, errors } = await fixture(t)
  for (const value of ['First', 'Second', '{invalid']) {
    await p.getByText('JSON',{exact:true}).click()
    await p.getByLabel('Layout JSON source').fill(
      value.startsWith('{')
        ? value
        : JSON.stringify({
            high_level_description: value,
            compositional_deconstruction: { background: value, elements: [] },
          })
    )
    await p.locator('dialog[open]').getByText('Apply layout').click()
    if (value.startsWith('{')) {
      await p.locator('dialog[open] [role=alert]').waitFor()
      await p.locator('dialog[open]').getByText('Cancel').click()
    }
    await p.waitForSelector('.paper')
    assert.equal(
      await p.getByLabel('Background').inputValue(),
      value === 'First' ? 'First' : 'Second'
    )
    assert.equal(await p.locator('.box').count(), 0)

    await p.click('a[href="/"]')
  }
  assert.deepEqual(errors, [])
})

test('locate, move and copy original pixels, restore, then submit a masked edit', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  const picture = await p.evaluate(() => {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 1024
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#102040'
    ctx.fillRect(0, 0, 1024, 1024)
    ctx.fillStyle = '#ff6600'
    ctx.fillRect(140, 140, 220, 220)
    return canvas.toDataURL().split(',')[1]
  })
  await p.route('**/*.png', (r) =>
    r.fulfill({ contentType: 'image/png', body: Buffer.from(picture, 'base64') })
  )
  const prompt = JSON.stringify({
    high_level_description: 'Orange square',
    compositional_deconstruction: { elements: [{ type: 'obj', desc: 'Orange square' }] },
  })
  await p.fill('#prompt', prompt)
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByText('Layout tools', { exact: true }).click()
  await p.waitForSelector('.box.located')
  await p.waitForSelector('.montage')
  const crop = p.locator('.box.located')
  const canvas = p.locator('.montage')
  const colors = () =>
    canvas.evaluate((c) =>
      [250, 762].map((x) => [...c.getContext('2d').getImageData(x, 250, 1, 1).data])
    )
  const orange = [255, 102, 0, 255],
    blue = [16, 32, 64, 255]
  assert.deepEqual(await colors(), [orange, blue])
  await p.getByText('Adjust crops', { exact: true }).click()
  await p.locator('.layers button').first().click()
  await p.getByLabel('X', { exact: true }).fill('120')
  await p.getByLabel('X', { exact: true }).press('Tab')
  await p.getByText(/Source · 125, 117/).waitFor()
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Undo"]')
  await p.locator('.layers button').first().click()
  await p.getByText(/Source · 125, 125/).waitFor()
  await p.getByText('Done', { exact: true }).click()
  await p.getByText('Move pixels', { exact: true }).click()
  const paper = await p.locator('.paper').boundingBox()
  await p.mouse.move(paper.x + paper.width / 4, paper.y + paper.height / 4)
  await p.mouse.down()
  await p.mouse.move(paper.x + paper.width * 0.75, paper.y + paper.height / 4, { steps: 5 })
  await p.mouse.up()
  assert.deepEqual(await colors(), [blue, orange])
  await p.getByText('Copy pixels', { exact: true }).click()
  assert.deepEqual(await colors(), [orange, orange])
  await p.getByText('Move pixels', { exact: true }).click()
  await p.click('[title="Undo"]')
  assert.deepEqual(await colors(), [orange, blue])
  await p.click('[title="Redo"]')
  await p.reload()
  await crop.waitFor()
  await p.waitForSelector('.montage')
  assert.deepEqual(await colors(), [blue, orange])
  const mask = p.getByText('Mask preview', { exact: true })
  await mask.click()
  const painted = await colors()
  assert.notDeepEqual(painted[0], orange)
  assert.notDeepEqual(painted[1], blue)
  await p.getByText('Copy pixels', { exact: true }).click()
  assert.deepEqual((await colors())[0], orange)
  await p.getByText('Move pixels', { exact: true }).click()
  await p.click('.ed-toolbar summary')
  await p.getByText('Edit from original').click()
  assert(await p.getByLabel('Keep moved details').isChecked())
  await p.click('#run')
  await waitForResults(p, 2)
  assert(jobs[1].init_png)
  assert.equal(jobs[1].denoise, 1)
  assert(jobs[1].noise_mask_png)
  assert(jobs[1].mask_png)
  assert.equal(jobs[1].mask_channel, 'red')
  assert.equal(jobs[1].snapback, true)
  assert.equal(jobs[1].reference_png, undefined)
  assert.deepEqual(jobs[1].structured.elements[0].bbox, [125, 625, 375, 875])
  assert(!('crop' in jobs[1].structured.elements[0]))
  const [init, noise, output] = await p.evaluate(
    async (images) =>
      Promise.all(
        images.map(async (png) => {
          const img = new Image()
          img.src = 'data:image/png;base64,' + png
          await img.decode()
          const canvas = document.createElement('canvas')
          canvas.width = canvas.height = img.width
          const ctx = canvas.getContext('2d')
          ctx.drawImage(img, 0, 0)
          return [
            img.width,
            ...[250, 762, 1010].map(
              (x) =>
                ctx.getImageData((x * img.width) / 1024, (250 * img.width) / 1024, 1, 1).data[0]
            ),
          ]
        })
      ),
    [jobs[1].init_png, jobs[1].noise_mask_png, jobs[1].mask_png]
  )
  assert.deepEqual(init, [1024, 255, 255, 16])
  assert.deepEqual(noise, [64, 255, 77, 0])
  assert.deepEqual(output, [1024, 255, 255, 0])
  const denoise = p.getByLabel('Denoise', { exact: true })
  await denoise.fill('0.45')
  if (await p.getByTitle('Show layout', { exact: true }).isVisible()) await p.getByTitle('Show layout', { exact: true }).click()
  await p.click('.ed-toolbar summary')
  await p.getByText('Clear inputs').click()
  assert(await denoise.isDisabled())
  assert.equal(await denoise.inputValue(), '1')
  assert.equal(await p.locator('.desk-reference-picture img').count(), 0)
  await p.click('#run')
  await waitForResults(p, 3)
  assert.equal(jobs[2].denoise, 1)
  assert.deepEqual(jobs[2].structured, jobs[1].structured)
  for (const key of ['init_png', 'reference_png', 'noise_mask_png', 'mask_png', 'snapback'])
    assert(!(key in jobs[2]))
  if (await p.getByTitle('Show layout', { exact: true }).isVisible()) await p.getByTitle('Show layout', { exact: true }).click()
  await p.click('.ed-toolbar summary')
  await p.getByText('Edit from original').click()
  await denoise.fill('0.45')
  if (await p.getByTitle('Show layout', { exact: true }).isVisible()) await p.getByTitle('Show layout', { exact: true }).click()
  await p.click('.ed-toolbar summary')
  await p.getByText('Layout only', { exact: true }).click()

  assert(await denoise.isDisabled())
  assert.equal(await denoise.inputValue(), '1')
  assert.deepEqual(errors, [])
})

test('a different enhanced prompt replaces the previous image editor', async (t) => {
  const { p, errors } = await fixture(t)
  const caption = (desc) =>
    JSON.stringify({
      high_level_description: desc,
      compositional_deconstruction: { background: desc, elements: [{ type: 'obj', desc }] },
    })
  await p.fill('#prompt', caption('Orange square'))
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action="layout"]')
  await p.waitForSelector('.box.located')

  await p.getByText('JSON',{exact:true}).click()
  await p.getByLabel('Layout JSON source').fill(caption('Blue triangle'))
  await p.locator('dialog[open]').getByText('Apply layout').click()
  await p.getByText(/Suggested positions/).waitFor()
  assert.equal(await p.getByLabel('Background').inputValue(), 'Blue triangle')
  assert.equal(await p.locator('.montage').count(), 0)
  assert.deepEqual(errors, [])
})

test('overlapping moves reopen with a mask and redraw from the original by default', async (t) => {
  const { p, errors, jobs } = await fixture(t)
  await p.fill(
    '#prompt',
    JSON.stringify({
      high_level_description: 'Orange square',
      compositional_deconstruction: { elements: [{ type: 'obj', desc: 'Orange square' }] },
    })
  )
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action="layout"]')
  await p.waitForSelector('.box.located')
  await p.evaluate(() => {
    const draft = JSON.parse(sessionStorage.getItem('imagen.draft'))
    const region = draft.layout.elements[0]
    region.bbox = [125, 625, 375, 875]
    draft.layout.elements.push({
      ...region,
      crop: [200, 150, 350, 330],
      bbox: [200, 640, 350, 800],
    })
    draft.draft.denoise = 0.45
    sessionStorage.setItem('imagen.draft', JSON.stringify(draft))
  })
  await p.reload()
  await p.waitForSelector('.montage')
  assert.equal(await p.getByText('Mask preview').getAttribute('aria-pressed'), 'true')
  await p.getByText('Copy pixels', { exact: true }).click()
  await p.click('.ed-toolbar summary')
  await p.getByText('Edit from original').click()
  assert.equal(await p.getByLabel('Keep moved details').isChecked(), false)
  await p.getByText(/Automatic mask · New positions/).waitFor()
  await p.click('#run')
  await waitForResults(p, 2)
  const mask = await p.evaluate(async (png) => {
    const img = new Image()
    img.src = 'data:image/png;base64,' + png
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = img.width
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0)
    return [250, 762].map((x) => ctx.getImageData(x, 250, 1, 1).data[0])
  }, jobs[1].mask_png)
  assert.deepEqual(mask, [0, 255])
  // Reopening this job must use its saved input and crop geometry, never
  // run object detection on the already edited result.
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action=layout]')
  await p.waitForSelector('.montage')
  assert.equal(
    await p.locator('img[alt="Original image"]').getAttribute('src'),
    '/v1/gallery/references/ref-0.png'
  )
  assert.equal(
    await p.getByText('Copy pixels', { exact: true }).getAttribute('aria-pressed'),
    'true'
  )
  assert.equal(await p.locator('.box.located').count(), 2)
  await p.click('.ed-toolbar summary')
  await p.getByText('Edit from original').click()
  await p.click('#run')
  await waitForResults(p, 3)
  assert.deepEqual(jobs[2], jobs[1])
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action=reuse]')
  await p.reload()
  assert.equal(await p.getByLabel('Keep moved details').isChecked(), false)
  const denoise = p.getByLabel('Denoise', { exact: true })
  await denoise.fill('0.45')
  await p.getByRole('button', { name: 'Create', exact: true }).click()
  assert(await denoise.isDisabled())
  assert.equal(await denoise.inputValue(), '1')
  assert.equal(await p.locator('.desk-reference-picture img').count(), 0)
  assert.deepEqual(errors, [])
})

const layoutForLinks = {
  width: 768,
  height: 1024,
  high_level_description: 'A rainy street.',
  elements: [
    { type: 'obj', desc: 'A man', bbox: [221, 154, 952, 780] },
    { type: 'obj', desc: 'A party hat', bbox: [175, 325, 300, 625], color_palette: ['#CC00CC'] },
    { type: 'text', desc: 'A sign', text: 'OPEN', bbox: [210, 739, 240, 840] },
  ],
}
const additions = {
  scene: 'The man wears a hot pink party hat.',
  subject: 'A pink cone sits on his head.',
  target: 'He wears a pink hat.',
}
async function linkEditor(t) {
  const f = await fixture(t)
  const { p } = f
  const requests = []
  let hold = false
  await p.route('**/v1/relate', (r) => {
    requests.push(r.request().postDataJSON())
    return r.fulfill({ status: 202, json: { mode: 'relate', id: 'relation', state: 'queued' } })
  })
  await p.route('**/v1/images/relation', (r) =>
    r.fulfill({
      json: {
        mode: 'relate',
        id: 'relation',
        state: hold ? 'running' : 'complete',
        descriptions: additions,
      },
    })
  )
  await p.getByText('Layout tools', { exact: true }).click()
  await p.setInputFiles('input[accept=".json"]', {
    name: 'layout.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(layoutForLinks)),
  })
  const layers = p.locator('.layers button')
  await layers.filter({ hasText: 'A party hat' }).click()
  const target = p.getByRole('combobox', { name: 'Attached to', exact: true })
  const rel = p.getByRole('combobox', { name: 'Relationship', exact: true })
  assert.equal(await target.locator('option').count(), 2)
  await target.selectOption('0')
  return {
    ...f,
    target,
    rel,
    layers,
    requests,
    wait: (value) => {
      hold = value
    },
  }
}

test('linking updates three descriptions, preserves geometry, follows reorder and supports undo, reuse and unlink', async (t) => {
  const { p, jobs, errors, target, rel, layers, requests } = await linkEditor(t)
  await rel.selectOption('Worn on head')
  await p.waitForSelector('.link-summary')
  assert.deepEqual(requests[0], {
    scene: 'A rainy street.',
    subject: 'A party hat',
    target: 'A man',
    palette: ['#CC00CC'],
    relationship: 'Worn on head',
  })
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Undo"]')
  await p.locator('.layers [aria-pressed=true]').click()
  assert.equal(await p.locator('.link-summary').count(), 0)
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Redo"]')
  await p.locator('.layers [aria-pressed=true]').click()
  await p.waitForSelector('.link-summary')
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Move earlier"]')
  await p.locator('.layers [aria-pressed=true]').click()
  assert.equal(await target.inputValue(), '1')
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Move later"]')
  await p.locator('.layers [aria-pressed=true]').click()
  assert.equal(await target.inputValue(), '0')
  await p.getByText('Refresh with Qwen', { exact: true }).click()
  await p.waitForFunction(() => !sessionStorage.getItem('imagen.relate'))
  assert.deepEqual(requests[1], requests[0])
  await p.getByText('Done', { exact: true }).click()
  await p.click('#run')
  await p.waitForSelector('#image')
  const expected = structuredClone(layoutForLinks)
  expected.high_level_description += '\n' + additions.scene
  expected.elements[0].desc += '\n' + additions.target
  expected.elements[1].desc += '\n' + additions.subject
  assert.deepEqual(jobs[0].structured, expected)
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action=reuse]')
  if (await p.getByTitle('Show layout', { exact: true }).isVisible()) await p.getByTitle('Show layout', { exact: true }).click()
  await layers.nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Duplicate region"]')
  await p.locator('.layers [aria-pressed=true]').click()
  assert.equal(await target.inputValue(), '-1')
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Undo"]')
  await p.locator('.layers [aria-pressed=true]').click()
  await p.getByText('Done', { exact: true }).click()
  await layers.first().click()
  assert.equal(await target.count(), 0)
  await p.getByText('Done', { exact: true }).click()
  await p.click('[title="Delete region"]')
  assert.equal(await p.locator('.link-badge').count(), 0)
  await p.click('[title="Undo"]')
  await layers.nth(1).click()
  await p.getByText('Unlink', { exact: true }).click()
  await p.getByText('Done', { exact: true }).click()
  await p.click('#run')
  await waitForResults(p, 2)
  assert.deepEqual(jobs[1].structured, layoutForLinks)
  assert.deepEqual(errors, [])
})

test('a late relationship result never replaces edits made while waiting', async (t) => {
  const { p, rel, wait, errors } = await linkEditor(t)
  wait(true)
  await rel.selectOption('Worn on head')
  await p.waitForFunction(() => !!sessionStorage.getItem('imagen.relate'))
  const desc = p.locator('.ed-right textarea').first()
  await desc.fill('A new hat')
  wait(false)
  await p.getByText(/Layout changed/).waitFor()
  assert.equal(await desc.inputValue(), 'A new hat')
  assert.equal(await p.locator('.link-summary').count(), 0)
  assert.deepEqual(errors, [])
})

test('a queued link survives a reload and updates the same draft away from Layout', async (t) => {
  const { p, rel, wait, errors } = await linkEditor(t)
  wait(true)
  await rel.selectOption('Worn on head')
  await p.waitForFunction(() => !!sessionStorage.getItem('imagen.relate'))
  await p.reload()
  await p.getByText(/Linking objects/).waitFor()
  await p.click('a[href="/gallery"]')
  wait(false)
  await p.waitForFunction(() => !sessionStorage.getItem('imagen.relate'))
  await p.click('a[href="/"]')
  await p.locator('.layers button').nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  assert.deepEqual(errors, [])
})

test('semantic ranking searches pixels across prompts without storing images locally', async (t) => {
  const { p, errors } = await fixture(t)
  await p.fill('#prompt', 'A pink cone on a hat')
  await p.click('#run')
  await p.waitForSelector('nav a[href="/gallery"] span')
  await p.fill('#prompt', 'A blue lake')
  await p.click('#run')
  await waitForResults(p, 2)
  await p.click('a[href="/gallery"]')
  const search = p.getByRole('searchbox')
  assert.equal(await p.locator('.gallery-title').count(), 0)
  assert.equal(await p.getByText('Semantic', { exact: true }).count(), 0)
  const tiles = p.locator('.desk-card-image img')
  await search.fill('Mann mit Partyhut')
  await p.waitForSelector('.desk-gallery-grid[aria-busy=false]')
  assert.deepEqual(await tiles.evaluateAll(nodes => nodes.map(n => n.alt)), ['A pink cone on a hat'])
  await search.fill('lake')
  assert.equal(await tiles.first().getAttribute('alt'), 'A blue lake')
  await p.waitForSelector('.desk-gallery-grid[aria-busy=false]')
  assert.deepEqual(await tiles.evaluateAll(nodes => nodes.map(n => n.alt)), ['A blue lake', 'A pink cone on a hat'])
  await p.getByLabel('Sort images').selectOption('oldest')
  assert.match(await tiles.first().getAttribute('alt'), /pink cone/)
  await search.fill('pink')
  await p.waitForSelector('.desk-gallery-grid[aria-busy=false]')
  assert.equal(await tiles.count(), 1)
  await p.route('**/v1/gallery/search', r => r.fulfill({ status: 503, json: {} }))
  await search.fill('blue')
  await p.getByText(/Image search unavailable/).waitFor()
  assert.equal(await tiles.first().getAttribute('alt'), 'A blue lake')
  await search.clear()
  assert.equal(await tiles.count(), 2)
  assert.equal(await p.getByLabel('Sort images').inputValue(), 'newest')
  assert.deepEqual(await p.evaluate(() => indexedDB.databases()), [])
  assert.deepEqual(errors, [])
})

test('history follows the selected recipe and protects drafts from late completions', async (t) => {
  const { p, jobs, pause, errors } = await fixture(t)
  const waitImages = count => waitForResults(p, count)
  const previous = p.getByTitle('Previous result')
  const next = p.getByTitle('Next result')
  await p.fill('#prompt', 'A red boat')
  await p.fill('#seed', '18446744073709551614')
  await p.selectOption('#sampler', 'heun')
  await p.getByLabel('Aspect ratio').selectOption({ label: '16:9' })
  await p.click('#run')
  await waitImages(1)
  await p.fill('#prompt', 'A green leaf')
  await p.fill('#seed', '7')
  await p.selectOption('#sampler', 'euler')
  await p.getByLabel('Aspect ratio').selectOption({ label: '1:1' })
  await p.click('.modes button:last-child')
  await p.click('#run')
  await waitImages(2)
  await previous.click()
  assert.equal(await p.inputValue('#prompt'), 'A red boat')
  assert.equal(await p.inputValue('#seed'), '18446744073709551614')
  assert.equal(await p.inputValue('#sampler'), 'heun')
  assert.equal(await p.getByLabel('Width', { exact: true }).inputValue(), '1280')
  await p.fill('#prompt', 'A red boat at sunset')
  await next.click()
  assert.equal(await p.inputValue('#prompt'), 'A green leaf')
  assert.equal(await p.inputValue('#seed'), '7')
  assert.equal(await p.locator('.modes button:last-child').getAttribute('aria-pressed'), 'true')
  await p.getByTitle('Previous result').click()
  assert.equal(await p.inputValue('#prompt'), 'A red boat at sunset')
  await p.getByTitle('Open viewer').click()
  await p.click('.desk-viewer [data-image-action=reuse]')
  assert.equal(await p.inputValue('#prompt'), 'A red boat')
  pause(true)
  await p.fill('#prompt', 'A new variation')
  await p.click('#run')
  await p.getByLabel('Server queue', { exact: true }).click()
  await p.locator('.desk-job').filter({ hasText: 'A green leaf' }).getByText('View').click()
  assert.equal(await p.inputValue('#prompt'), 'A green leaf')
  await p.reload()
  await p.waitForSelector('progress[value="4"]')
  pause(false)
  await waitImages(3)
  assert.equal(await p.locator('#image').getAttribute('alt'), 'A green leaf')
  assert.equal(await p.inputValue('#prompt'), 'A green leaf')
  await previous.click()
  assert.equal(await p.inputValue('#prompt'), 'A red boat')
  assert.equal(jobs.length, 3)
  assert.deepEqual(errors, [])
})

test('open a past layout from Jobs, branch it, and reopen the unchanged original', async (t) => {
  const { p, jobs, layers, rel, errors, recent } = await linkEditor(t)
  await rel.selectOption('Worn on head')
  await p.waitForSelector('.link-summary')
  await p.getByText('Done', { exact: true }).click()
  await p.fill('#seed', '1977')
  await p.selectOption('#sampler', 'heun')
  await p.click('#run')
  await p.waitForSelector('#image')
  const original = structuredClone(jobs[0])
  await p.getByText('Set layout aside').click()
  await p.fill('#prompt', 'A second job')
  await p.fill('#seed', '42')
  await p.selectOption('#sampler', 'euler')
  await p.click('#run')
  await waitForResults(p, 2)
  recent.length = 0
  await p.reload()
  await p.waitForSelector('#run:enabled')
  await p.getByRole('button', { name: 'Server queue' }).click()
  assert.equal(await p.locator('#job-queue .desk-job').count(), 2)
  await p.locator('.desk-job').filter({ hasText: 'Seed 1977' }).getByText('Layout').click()
  await layers.nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  assert.equal(await p.getByLabel('Width', { exact: true }).first().inputValue(), '768')
  await p.getByText('Done', { exact: true }).click()
  await layers.nth(2).click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'OPEN')
  await p.getByLabel('Exact text').fill('CLOSED')
  await p.getByText('Done', { exact: true }).click()
  assert.equal(jobs.length, 2)
  assert.equal(await p.inputValue('#seed'), '1977')
  assert.equal(await p.inputValue('#sampler'), 'heun')
  await p.click('#run')
  await waitForResults(p, 3)
  const changed = structuredClone(original)
  changed.structured.elements[2].text = 'CLOSED'
  assert.deepEqual(jobs[2], changed)
  await p.reload()
  await p.getByTitle('Previous result').click()
  await p.getByTitle('Previous result').click()
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action=layout]')
  await layers.nth(2).click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'OPEN')
  await p.getByText('Done', { exact: true }).click()
  await p.click('#run')
  await waitForResults(p, 4)
  assert.deepEqual(jobs[3], original)
  assert.deepEqual(errors, [])
})

test('history keeps original edit inputs and settings when applying a new layout', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.fill('#prompt', 'A teal teapot')
  await p.setInputFiles('input[type=file]', {
    name: 'teapot.png',
    mimeType: 'image/png',
    buffer: png,
  })
  await p.getByRole('button', { name: 'Edit', exact: true }).click()
  await p.getByLabel('Start from Picture 1').check()
  await p.getByLabel('Denoise', { exact: true }).fill('0.45')
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByRole('button', { name: 'Create', exact: true }).click()
  await p.getByRole('button', { name: 'Server queue' }).click()
  await p.locator('#job-queue').getByText('Layout', { exact: true }).click()
  assert.equal(await p.locator('#prompt').innerText(), 'A teal teapot')
  await p.locator('#prompt').fill('A gold teapot')
  await p.click('#run')
  await waitForResults(p, 2)
  assert.equal(jobs[1].init_png, jobs[0].init_png)
  assert.equal(jobs[1].denoise, 0.45)
  assert.equal(jobs[1].structured.high_level_description, 'A gold teapot')
  assert.equal(jobs[0].prompt, 'A teal teapot')
  assert.deepEqual(errors, [])
})

test('shared resolution controls set layout dimensions up to 4096', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.fill('#prompt', 'A glacier lake')
  await p.getByLabel('Aspect ratio').selectOption({ label: '1:1' })
  await p.locator('#resolution').press('End')
  assert.equal(await p.getByLabel('Width', { exact: true }).inputValue(), '4096')
  assert.equal(await p.getByLabel('Height', { exact: true }).inputValue(), '4096')
  await p.getByText(/Tiled VAE/).waitFor()
  await p.getByText('Layout tools', { exact: true }).click()
  await p.click('.scene-controls summary')
  assert.equal(await p.getByLabel('Canvas presets').count(), 0)
  await p.locator('#resolution').press('Home')
  assert.equal(await p.getByText(/Tiled VAE/).count(), 0)
  await p.locator('#resolution').press('End')

  await p.click('#run')
  await p.waitForSelector('#image')
  assert.deepEqual([jobs[0].width, jobs[0].height], [4096, 4096])
  assert.deepEqual(errors, [])
})

test('model selection keeps separate sampling settings and persists the FLUX recipe', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.selectOption('#sampler', 'heun')
  await p.selectOption('#image-model', 'flux3')
  assert.equal(await p.inputValue('#scheduler'), 'simple')
  assert.equal(await p.inputValue('#sampler'), 'euler')
  assert.equal(await p.getAttribute('#resolution', 'max'), '256')
  assert.equal(await p.locator('#adaptive-cache').count(), 0)
  await p.selectOption('#sampler', 'er_sde')
  await p.selectOption('#image-model', 'ideogram')
  assert.equal(await p.inputValue('#sampler'), 'heun')
  assert.equal(await p.inputValue('#scheduler'), 'ideogram4')
  await p.selectOption('#image-model', 'flux3')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].model, 'flux3')
  assert.equal(jobs[0].sampler, 'er_sde')
  assert.equal(jobs[0].steps, 16)
  assert.equal(jobs[0].cfg, 1)
  await p.reload()
  await p.waitForSelector('#run:enabled')
  assert.equal(await p.inputValue('#image-model'), 'flux3')
  assert.deepEqual(errors, [])
})

test('FLUX uses ordered references and keeps 4096 layout renders independent of edit settings', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.selectOption('#image-model', 'flux3')
  await p.getByRole('button', { name: 'Edit', exact: true }).first().click()
  await p.setInputFiles('input[type=file]', ['coast.png', 'poster.png'].map(name =>
    ({ name, mimeType: 'image/png', buffer: png })))
  await p.waitForFunction(() => document.querySelectorAll('.desk-reference-picture img').length === 2)
  await p.fill('#prompt', 'A lighthouse')
  await p.locator('.desk-reference-picture').nth(1).click()
  assert.match(await p.locator('.picture-chip').innerText(), /poster/)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.match(jobs[0].prompt, /<ref_image_1>/)
  assert.equal(jobs[0].model, 'flux3')
  assert.equal(jobs[0].reference_png.length, 2)
  assert.equal(jobs[0].init_png, undefined)
  await p.fill('#prompt', 'A lighthouse')
  await p.getByText('Layout tools', { exact: true }).click()
  await p.click('.scene-controls summary')
  await p.getByLabel('Aspect ratio').selectOption({ label: '1:1' })
  await p.locator('#resolution').press('End')
  await p.click('.ed-toolbar summary')
  await p.getByText('Clear inputs').click()
  await p.click('#run')
  await waitForResults(p, 2)
  assert.equal(jobs[1].structured.high_level_description, 'A lighthouse')
  assert.equal(jobs[1].model, 'flux3')
  assert.equal(jobs[1].width, 4096)
  assert.equal(jobs[1].denoise, 1)
  assert.equal(jobs[1].reference_png, undefined)
  assert.deepEqual(errors, [])
})

test('FLUX multi-reference layouts preserve source coordinates when moving the target', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.selectOption('#image-model', 'flux3')
  await p.setInputFiles('input[type=file]', ['coast.png', 'poster.png'].map(name =>
    ({ name, mimeType: 'image/png', buffer: png })))
  await p.waitForFunction(() => document.querySelectorAll('.desk-reference-picture img').length === 2)
  await p.fill('#prompt', 'Move the orange circle')
  await p.getByText('Layout tools', { exact: true }).click()
  const view = p.getByLabel('Layout view')
  await view.selectOption('1')
  await p.locator('.ed-tools button').nth(2).click()
  const box = await p.locator('.paper').boundingBox()
  const point = (x, y) => p.mouse.move(box.x + box.width * x, box.y + box.height * y)
  await point(0.1, 0.1)
  await p.mouse.down()
  await point(0.4, 0.4)
  await p.mouse.up()
  await p.getByText('Done', { exact: true }).click()
  await view.selectOption('-1')
  await p.locator('.layers button').first().click()
  await p.getByLabel('X', {exact:true}).fill('512')
  await p.getByLabel('X', {exact:true}).press('Tab')
  await p.getByText('Done', { exact: true }).click()
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].reference_png.length, 2)
  const {crop,bbox,reference_index} = jobs[0].structured.elements[0]
  assert.match(jobs[0].structured.high_level_description, /Relocate <obj_1> from <ref_image_1>/)
  assert.match(jobs[0].structured.high_level_description, /without leaving a duplicate/)
  assert.equal(reference_index,1)
  assert.ok(Math.abs(crop[1]-100)<6)
  assert.equal(bbox[1],500)
  assert.ok(!jobs[0].init_png && !jobs[0].noise_mask_png)
  assert.deepEqual(errors, [])
})

test('FLUX edit acceleration follows the profile without a job setting', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.selectOption('#image-model', 'flux3')
  await p.click('.modes button:last-child')
  assert.equal(await p.locator('#reference-cache').count(), 0)
  await p.setInputFiles('input[type=file]', { name: 'scene.png', mimeType: 'image/png', buffer: png })
  await p.waitForSelector('.desk-reference-picture img')
  assert.equal(await p.locator('#reference-cache').count(), 0)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].reference_cache, undefined)
  assert.equal(jobs[0].mode, 'speed')
  assert.equal(jobs[0].reference_png.length, 1)
  assert.equal(jobs[0].steps, 16)
  assert.equal(jobs[0].scheduler, 'simple')
  await p.click('.modes button:first-child')
  assert.equal(await p.locator('#reference-cache').count(), 0)
  await p.click('#run')
  await waitForResults(p, 2)
  assert.equal(jobs[1].reference_cache, undefined)
  assert.equal(jobs[1].mode, 'quality')
  assert.deepEqual(errors, [])
})

test('server profiles drive selection, limits and submissions for a third backend', async (t) => {
  const { p, jobs, errors } = await fixture(t, {
    fixture: {
      label: 'Fixture model', sampler: 'heun', scheduler: 'simple', steps: 24, cfg: 4,
      samplers: ['heun'], schedulers: ['simple'], max_side: 1536, max_references: 2,
      guidance: true, adaptive_cache: false, caption: 'description',
    },
  })
  await p.selectOption('#image-model', 'fixture')
  assert.equal(await p.textContent('#image-model option:checked').then(x => x.trim()), 'Fixture model')
  assert.equal(await p.inputValue('#sampler'), 'heun')
  assert.equal(await p.inputValue('#scheduler'), 'simple')
  assert.equal(await p.getAttribute('#resolution', 'max'), '96')
  await p.click('.modes button:last-child')
  assert.equal(await p.locator('#adaptive-cache').count(), 0)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].model, 'fixture')
  assert.equal(jobs[0].steps, 24)
  assert.equal(jobs[0].cfg, 4)
  assert.deepEqual(errors, [])
})

test('Anima accepts text only and never submits the previous image or layout', async (t) => {
  const { p, jobs, errors } = await fixture(t, {
    anima: {
      label: 'Anima Turbo 1.2b', sampler: 'euler', scheduler: 'simple', steps: 10, cfg: 1,
      samplers: ['euler'], schedulers: ['simple', 'custom'], max_side: 1920, max_references: 0,
      guidance: false, adaptive_cache: false, caption: 'none', layout: 'none', speed_precision: 'BF16 + INT8',
    },
  })
  await p.setInputFiles('input[type=file]', { name: 'scene.png', mimeType: 'image/png', buffer: png })
  await p.waitForSelector('.desk-reference-picture img')
  await p.locator('.dimensions-row input').first().fill('3072')
  await p.locator('.dimensions-row input').last().fill('2048')
  await p.click('.modes button:last-child')
  await p.selectOption('#image-model', 'anima')
  assert.equal(await p.locator('a[href="/layout"],.desk-references').count(), 0)
  assert.equal(await p.getAttribute('.modes button:first-child', 'aria-pressed'), 'true')
  assert.equal(await p.locator('.modes button').filter({ hasText: 'BF16' }).count(), 2)
  assert.match(await p.locator('.modes button:last-child').innerText(), /BF16 [+] INT8/)
  await p.locator('.first-row input').first().fill('6')
  assert.doesNotMatch(await p.locator('.modes button:last-child').innerText(), /INT8/)
  await p.locator('.first-row input').first().fill('10')
  await p.click('.modes button:last-child')
  assert.equal(await p.getByRole('button', { name: /layout|enhance/i }).count(), 0)
  assert.equal(await p.locator('.dimensions-row input').first().inputValue(), '1920')
  assert.equal(await p.locator('.dimensions-row input').last().inputValue(), '1280')
  assert.equal(await p.getAttribute('#resolution','max'), '40')
  await p.fill('#prompt', 'A red train over the sea in watercolor')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].model, 'anima')
  assert.equal(jobs[0].mode, 'speed')
  assert.equal(jobs[0].steps, 10)
  assert.equal(jobs[0].denoise, 1)
  for (const key of ['init_png','reference_png','structured','cache_threshold']) assert.equal(jobs[0][key], undefined)
  assert.equal(await p.locator('[data-image-action="layout"],[data-image-action="edit"]').count(), 0)
  await p.selectOption('#image-model', 'ideogram')
  assert.equal(await p.getByText('Layout tools').count(), 1)
  await p.selectOption('#image-model', 'flux3')
  assert.equal(await p.locator('.desk-references').count(), 1)
  assert.deepEqual(errors, [])
})

test('GPU controls show the HTTP status when a proxy returns HTML', async (t) => {
  const { p, errors } = await fixture(t)
  await p.route('**/v1/load', route => route.fulfill({
    status: 502, contentType: 'text/html', body: '<html>Bad gateway</html>',
  }))
  const controls = p.locator('.gpu-controls')
  await controls.locator('summary').click()
  await controls.getByRole('button', { name: 'Load Quality', exact: true }).click()
  await p.getByText('Server request failed (HTTP 502).').waitFor()
  assert.deepEqual(errors, [])
})

test('select a box or a list row, cancel with Escape, then generate without leaving the canvas', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  assert.deepEqual(
    await p
      .locator('nav a')
      .allTextContents()
      .then((xs) => xs.map((x) => x.trim())),
    ['Generate', 'Gallery'],
  )
  await p.getByText('Layout tools').click()
  await p.setInputFiles('input[accept=".json"]', '../tools/imagegen/poster.json')
  await p.waitForSelector('.box')
  await p.locator('.box').first().click()
  const modal = p.getByRole('dialog', { name: 'Object settings' })
  await modal.waitFor()
  const original = await p.getByLabel('Exact text').inputValue()
  await p.getByLabel('Exact text').fill('NORTH')
  await p.keyboard.press('Escape')
  await p.locator('.layers button').first().click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), original)
  const b = await p.locator('.box.chosen').boundingBox()
  const d = await modal.boundingBox()
  assert(d.x + d.width <= b.x || d.x >= b.x + b.width)
  await p.getByLabel('Exact text').fill('SOUTH')
  await modal.getByText('Done').click()
  await p.fill('#seed', '879')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].structured.elements[0].text, 'SOUTH')
  assert.equal(jobs[0].seed, '879')
  assert.deepEqual(errors, [])
})

test('picture mentions follow selection, replacement, reordering and model syntax', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.setInputFiles(
    'input[type=file]',
    ['coast.png', 'sky.png'].map((name) => ({ name, mimeType: 'image/png', buffer: png })),
  )
  await p.locator('.desk-reference-picture').nth(1).waitFor()
  const prompt = p.locator('#prompt')
  await prompt.fill('Use sky')
  await prompt.press('End')
  await prompt.press('ArrowLeft')
  await prompt.press('ArrowLeft')
  await prompt.press('ArrowLeft')
  await prompt.press('@')
  await p.locator('.picture-menu button').last().click()
  assert.equal(await p.locator('.picture-chip').innerText(), 'sky.png')
  await p.locator('.picture-chip').click()
  await p.locator('.picture-menu button').first().click()
  await p.click('[title="Move earlier"]:enabled')
  assert.equal(await p.locator('.picture-chip').innerText(), 'coast.png')
  await p.selectOption('#image-model', 'flux3')
  await p.getByLabel('Start from Picture 1').check()
  assert.doesNotMatch(await prompt.innerText(), /Picture |ref_image/)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].prompt, 'Use <ref_image_0>sky')
  assert.deepEqual(errors, [])
})

test('enhance can keep only the description, with structured data outside the text field', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.getByRole('button', { name: 'Enhance', exact: true }).click()
  await p.getByText('Use description only').click()
  assert.equal(await p.inputValue('#prompt'), 'Sunset')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].prompt, 'Sunset')
  assert.equal(jobs[0].structured, undefined)
  assert.deepEqual(errors, [])
})

test('pasting JSON routes to review and preserves the exact caption option', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  const original = await p.inputValue('#prompt')
  const caption = JSON.stringify({
    high_level_description: 'Moon',
    compositional_deconstruction: { elements: [{ desc: 'Boat' }] },
  })
  await p.locator('#prompt').evaluate((el, data) => {
    const clipboardData = new DataTransfer()
    clipboardData.setData('text/plain', data)
    el.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }))
  }, caption)
  assert.equal(await p.inputValue('#prompt'), original)
  assert.equal(await p.getByLabel('Layout JSON source').inputValue(), caption)
  await p.getByRole('button', { name: 'Use original JSON' }).click()
  assert.equal(await p.locator('#prompt').count(), 0)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].prompt, caption)
  await p.getByText('Review saved JSON').click()
  await p.getByRole('button', { name: 'Apply layout' }).click()
  assert.equal(await p.inputValue('#prompt'), 'Moon')
  assert.equal(await p.locator('.layers button').count(), 1)
  assert.deepEqual(errors, [])
})

test('tablet canvas keeps one toolbar and both navigation arrows', async t => {
  const {p,errors} = await fixture(t)
  await p.setViewportSize({width:1280, height:790})
  await p.selectOption('.top #image-model','flux3')
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByText('Layout tools').click()
  assert.equal(await p.locator('.filmstrip,.result-seed,footer #image-model').count(),0)
  assert.ok((await p.locator('.paper').boundingBox()).height > 500)
  assert.ok((await p.locator('.desk-result-toolbar').boundingBox()).height < 55)
  assert.ok((await p.locator('.queue-toggle').boundingBox()).x > 1150)
  assert.equal(await p.locator('[aria-label="Image actions"]').count(), 0)
  await p.getByTitle('Show result').click()
  await p.waitForSelector('#image')
  assert.equal(await p.locator('.paper').isVisible(), false)
  await p.getByTitle('Show layout', { exact: true }).click()
  await p.waitForSelector('.paper')
  await p.getByTitle('Open viewer').click()
  await p.waitForSelector('.desk-viewer [data-image-action=download]')
  await p.keyboard.press('Escape')
  await p.waitForSelector('.desk-viewer', { state: 'hidden' })
  await p.click('.ed-toolbar summary')
  await p.getByText('Grid',{exact:true}).click()
  assert.ok(await p.locator('.paper.grid').isVisible())
  for(const width of [1024,820,390,340]) {
    await p.setViewportSize({width,height:790})
    assert.ok(await p.getByTitle('Previous result').isVisible())
    assert.ok(await p.getByTitle('Next result').isVisible())
    assert.ok(await p.locator('#image-model').isVisible())
  }
  assert.deepEqual(errors,[])
})

test('compact prompt actions and right-hand Jobs drawer fit a narrow tablet panel', async t => {
  const { p, errors } = await fixture(t)
  await p.setViewportSize({ width: 1280, height: 790 })
  await p.evaluate(() => localStorage.setItem('imagen.panel', '490'))
  await p.reload()
  await p.waitForSelector('#run:enabled')
  const toolbar = p.locator('.desk-prompt-toolbar')
  for (const structured of [false, true]) {
    if (structured) await p.getByText('Layout tools').click()
    assert.deepEqual(await toolbar.locator('button').evaluateAll(nodes =>
      nodes.map(n => n.getAttribute('aria-label'))), ['Enhance', 'Previous prompt', 'Next prompt'])
    assert.ok((await toolbar.boundingBox()).height <= 46)
    assert.equal(await p.locator('.examples,[aria-label="Example prompt"]').count(), 0)
    const original = await p.inputValue('#prompt')
    const edit = structured ? 'A red tower' : 'A tall tree'
    await p.fill('#prompt', edit)
    await p.getByTitle('Previous prompt').click()
    assert.equal(await p.inputValue('#prompt'), original)
    await p.getByTitle('Next prompt').click()
    assert.equal(await p.inputValue('#prompt'), edit)
  }
  const height = async () => (await p.locator('#prompt').boundingBox()).height
  const initial = await height()
  await p.locator('.prompt-grip').press('ArrowDown')
  assert.equal(await height(), initial + 32)
  for (const width of [1280, 390]) {
    await p.setViewportSize({ width, height: 790 })
    await p.locator('.queue-toggle').click()
    const drawer = p.locator('#job-queue')
    await drawer.waitFor()
    await drawer.evaluate(el => Promise.all(el.getAnimations().map(a => a.finished)))
    const box = await drawer.boundingBox()
    assert.equal(box.x + box.width, width)
    assert.equal(box.height, 790)
    assert.ok(box.width <= 460)
    if (width === 1280) await p.mouse.click(100, 120)
    else await p.keyboard.press('Escape')
    await drawer.waitFor({ state: 'hidden' })
  }
  assert.deepEqual(errors, [])
})

test('gallery keeps ratings and pinning in the viewer and confirms removal', async t => {
  const { p, errors } = await fixture(t)
  await p.setViewportSize({ width: 1280, height: 790 })
  await p.getByLabel('Aspect ratio').selectOption({ label: '3:4' })
  await p.click('#run')
  await waitForResults(p, 1)
  await p.click('a[href="/gallery"]')
  const tile = p.locator('.desk-card-image')
  await tile.click()
  await p.getByRole('button', { name: 'Pin', exact: true }).click()
  await p.waitForSelector('.desk-card-pin', { state: 'attached' })
  await p.locator('.desk-viewer .star').last().click()
  await p.waitForSelector('.desk-card-rating', { state: 'attached' })
  await p.keyboard.press('Escape')
  const box = await tile.boundingBox()
  assert.ok(Math.abs(box.width / box.height - 0.75) < 0.001)
  assert.ok(box.width < 400)
  const stars = await tile.locator('.desk-card-rating').boundingBox()
  assert.ok(stars.y + stars.height < (await tile.locator('.desk-card-pin').boundingBox()).y)
  await tile.click()
  await p.locator('.desk-viewer .star').last().click()
  await p.waitForSelector('.desk-card-rating', { state: 'detached' })
  await p.getByText('Delete image', { exact: true }).click()
  await p.locator('.remove-dialog').getByText('Delete permanently', { exact: true }).click()
  await p.getByText('No images in this view').waitFor()
  assert.deepEqual(errors, [])
})

test('editor: prompt history follows reference IDs across reordering and removal', async t => {
  const { p, jobs } = await fixture(t)
  await p.setInputFiles('input[type=file]',
    ['coast.png', 'sky.png'].map(name => ({ name, mimeType: 'image/png', buffer: png })))
  await p.locator('.desk-reference-picture').nth(1).waitFor()
  await p.fill('#prompt', 'Use ')
  await p.locator('#prompt').press('End')
  await p.locator('.desk-reference-picture').first().click()
  await p.click('[title="Move earlier"]:enabled')
  await p.getByTitle('Previous prompt').click()
  assert.equal(await p.locator('.picture-chip').count(), 0)
  await p.getByTitle('Next prompt').click()
  assert.equal(await p.locator('.picture-chip').innerText(), 'coast.png')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].prompt, 'Use <Picture 2>')
  await p.locator('[title="Remove from this prompt"]').last().click()
  assert.equal(await p.locator('.picture-chip').count(), 0)
  assert.doesNotMatch(await p.locator('#prompt').innerText(), /Picture|sky.png/)
})

async function radioScene(p) {
  await p.getByText('Layout tools').click()
  await p.setInputFiles('input[accept=".json"]', '../tools/imagegen/radio.json')
  await p.waitForSelector('.box')
}

test('editor: every layout entry point resumes a parked scene without losing edits', async t => {
  const { p } = await fixture(t)
  await radioScene(p)
  for (const action of ['Layout tools', '+ Object', '+ Text', 'Resume layout']) {
    await p.getByText('Set layout aside').click()
    await p.fill('#prompt', 'New caption ' + action)
    await p.getByLabel('Width', {exact:true}).first().fill('1440')
    await p.getByText(action, {exact:true}).click()
    assert.equal(await p.locator('.box').count(), 5)
    assert.equal(await p.inputValue('#prompt'), 'New caption ' + action)
    assert.equal(await p.getByLabel('Width', {exact:true}).first().inputValue(), '1440')
  }
})

test('editor: typing a brace or a code fence keeps plain text editable', async t => {
  const { p } = await fixture(t)
  for (const text of ['{this is a note}', '```blue']) {
    await p.fill('#prompt', '')
    await p.locator('#prompt').pressSequentially(text)
    assert.equal(await p.locator('#prompt').count(), 1)
    assert.equal(await p.inputValue('#prompt'), text)
  }
})

test('editor: undo and redo only affect the fields changed by the action', async t => {
  const { p } = await fixture(t)
  await radioScene(p)
  await p.locator('.layers button').first().click()
  await p.locator('dialog[open] textarea').first().fill('test change')
  await p.getByText('Done', {exact:true}).click()
  await p.fill('#prompt', 'New caption')
  await p.getByLabel('Width', {exact:true}).first().fill('1440')
  for (const action of ['Undo','Redo']) {
    await p.getByTitle(action,{exact:true}).click()
    assert.equal(await p.getByLabel('Width',{exact:true}).first().inputValue(), '1440')
    assert.equal(await p.inputValue('#prompt'), 'New caption')
    assert.equal((await p.locator('.layers button').first().innerText()).includes('test change'), action === 'Redo')
  }
  await p.getByTitle('Previous prompt').click()
  assert.match(await p.inputValue('#prompt'), /orange portable radio/)
  assert.match(await p.locator('.layers button').first().innerText(), /test change/)
})

test('editor: correcting a crop preserves a separate move destination', async t => {
  const { p } = await fixture(t)
  await p.fill('#prompt', JSON.stringify({
    high_level_description: 'Orange square',
    compositional_deconstruction: { elements: [{type:'obj', desc:'Orange square'}] }
  }))
  await p.click('#run')
  await p.waitForSelector('#image')
  await p.getByText('Layout tools').click()
  await p.waitForSelector('.box.located')
  async function position(x) {
    await p.locator('.layers button').first().click()
    const field = p.getByLabel('X',{exact:true})
    if (x) {
      await field.fill(x)
      await field.press('Tab')
    }
    const result = await field.inputValue()
    await p.getByText('Done',{exact:true}).click()
    return result
  }
  await p.getByText('Move pixels',{exact:true}).click()
  const target = await position('640')
  await p.getByText('Adjust crops',{exact:true}).click()
  await position('120')
  await p.getByText('Move pixels',{exact:true}).click()
  assert.equal(await position(), target)
})

test('editor: keyboard submission waits for reference uploads just like Generate', async t => {
  const { p, jobs } = await fixture(t)
  let resume
  const gate = new Promise(resolve => { resume = resolve })
  await p.route('**/v1/gallery/reference', async r => { await gate; await r.fallback() })
  const pending = p.waitForRequest(r => r.url().endsWith('/v1/gallery/reference'))
  await p.setInputFiles('input[type=file]', {name:'sky.png', mimeType:'image/png', buffer:png})
  await pending
  assert.ok(await p.locator('#run').isDisabled())
  await p.locator('#prompt').press('Control+Enter')
  resume()
  await p.waitForSelector('.desk-reference-picture')
  assert.equal(jobs.length, 0)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].reference_png.length, 1)
})

test('editor: picture identities survive reload, changing model, saved recipes and layout export', async t => {
  const { p, jobs, errors } = await fixture(t)
  await p.setInputFiles('input[type=file]',
    ['coast.png', 'sky.png'].map(name => ({ name, mimeType: 'image/png', buffer: png })))
  await p.locator('.desk-reference-picture').nth(1).waitFor()
  await p.fill('#prompt', 'Use ')
  await p.locator('#prompt').press('End')
  await p.locator('.desk-reference-picture').first().click()
  await p.getByText('Layout tools').click()
  await p.click('.desk-reference-card [title="Move earlier"]:enabled')
  await p.reload()
  await p.waitForSelector('.picture-chip')
  assert.equal(await p.locator('.picture-chip').innerText(), 'coast.png')
  await p.selectOption('#image-model', 'flux3')
  await p.getByText('JSON',{exact:true}).click()
  const json = JSON.parse(await p.getByLabel('Layout JSON source').inputValue())
  assert.equal(json.high_level_description, 'Use <ref_image_1>')
  await p.locator('dialog[open]').getByText('Cancel').click()
  const request = p.waitForRequest(r => r.url().endsWith('/v1/images'))
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal((await request).postDataJSON().studio.layout.high_level_description, 'Use <ref_image_1>')
  assert.equal(jobs[0].structured.high_level_description, 'Use <ref_image_1>')
  await p.getByTitle('Open viewer').click()
  await p.click('[data-image-action=reuse]')
  assert.equal(await p.locator('.picture-chip').innerText(), 'coast.png')
  await p.selectOption('#image-model', 'ideogram')
  await p.getByText('JSON',{exact:true}).click()
  assert.equal(JSON.parse(await p.getByLabel('Layout JSON source').inputValue()).high_level_description, 'Use <Picture 2>')
  assert.deepEqual(errors, [])
})

test('editor: FLUX crop and active source follow the picture through reorder and undo', async t => {
  const { p, jobs } = await fixture(t)
  await p.selectOption('#image-model', 'flux3')
  await p.setInputFiles('input[type=file]', ['coast.png', 'sky.png'].map(name =>
    ({ name, mimeType: 'image/png', buffer: png })))
  await p.locator('.desk-reference-picture').nth(1).waitFor()
  await p.getByText('Layout tools').click()
  const view = p.getByLabel('Layout view')
  await view.selectOption('1')
  await p.locator('.ed-tools button').nth(2).click()
  const box = await p.locator('.paper').boundingBox()
  await p.mouse.move(box.x + 30, box.y + 30)
  await p.mouse.down()
  await p.mouse.move(box.x + 130, box.y + 130, {steps: 5})
  await p.mouse.up()
  await p.getByText('Done', {exact:true}).click()
  await p.click('.desk-reference-card [title="Move earlier"]:enabled')
  assert.equal(await view.inputValue(), '0')
  await p.getByTitle('Undo', {exact:true}).click()
  await p.getByTitle('Redo', {exact:true}).click()
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].structured.elements[0].reference_index, 0)
  assert.match(jobs[0].structured.high_level_description, /from <ref_image_0>/)
})

test('editor: a parked layout and its history survive visiting Gallery', async t => {
  const { p } = await fixture(t)
  await radioScene(p)
  await p.getByTitle('Duplicate region').click()
  await p.fill('#prompt', 'Radio on a table')
  await p.getByText('Set layout aside').click()
  await p.click('a[href="/gallery"]')
  await p.click('a[href="/"]')
  await p.getByText('Resume layout').click()
  assert.equal(await p.locator('.box').count(), 6)
  await p.getByTitle('Previous prompt').click()
  assert.match(await p.inputValue('#prompt'), /orange portable radio/)
  await p.getByTitle('Next prompt').click()
  assert.equal(await p.inputValue('#prompt'), 'Radio on a table')
  await p.getByTitle('Undo', {exact:true}).click()
  assert.equal(await p.locator('.box').count(), 5)
  await p.getByTitle('Redo', {exact:true}).click()
  assert.equal(await p.locator('.box').count(), 6)
  await p.getByText('Set layout aside').click()
  await p.reload()
  await p.getByText('Resume layout').click()
  assert.equal(await p.locator('.box').count(), 6)
})

test('editor: one click switches rows or boxes and Escape only cancels the current inspector', async t => {
  const { p, errors } = await fixture(t)
  await p.setViewportSize({width:1280, height:790})
  await p.getByText('Layout tools').click()
  await p.setInputFiles('input[accept=".json"]', '../tools/imagegen/poster.json')
  const rows = p.locator('.layers button')
  const dialog = p.getByRole('dialog', {name:'Object settings'})
  await rows.first().click()
  await dialog.getByLabel('Exact text').fill('NORTH')
  await rows.nth(1).click()
  assert.equal(await dialog.getByLabel('Exact text').inputValue(), 'BERLIN 22:15')
  await dialog.getByLabel('Exact text').fill('SOUTH')
  await p.keyboard.press('Escape')
  await rows.first().click()
  assert.equal(await dialog.getByLabel('Exact text').inputValue(), 'NORTH')
  await p.locator('.box').nth(1).click()
  assert.equal(await dialog.getByLabel('Exact text').inputValue(), 'BERLIN 22:15')
  const b = await p.locator('.box').last().boundingBox()
  await p.mouse.move(b.x + b.width / 2, b.y + 35)
  await p.mouse.down()
  await p.mouse.move(b.x + b.width / 2, b.y + 55, {steps:4})
  await p.mouse.up()
  assert.equal(await dialog.isVisible(), false)
  assert.equal(await p.locator('.chosen').getAttribute('data-region'), '2')
  assert.ok((await p.locator('.box').last().boundingBox()).y > b.y + 18)
  assert.deepEqual(errors, [])
})

test('editor: cycle nested boxes by area and list order, then drag the selected layer', async t => {
  const { p, errors } = await fixture(t)
  await p.getByText('Layout tools').click()
  const elements = [[50,50,950,950], [300,300,700,700], [300,300,700,700], [400,400,600,600]]
    .map((bbox, i) => ({bbox, type:'obj', desc:'Layer ' + i}))
  await p.setInputFiles('input[accept=".json"]', {
    name:'nested.json', mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify({high_level_description:'Nested boxes',elements})),
  })
  await p.waitForSelector('.box')
  const paper = await p.locator('.paper').boundingBox()
  const x = paper.x + paper.width / 2, y = paper.y + paper.height / 2
  const chosen = p.locator('.box.chosen')
  for (const [offset,index] of [[0,3],[5,1],[0,2],[0,0],[0,3],[15,3],[15,1]]) {
    await p.mouse.click(x + offset, y)
    await p.locator('.region-pop[open]').waitFor()
    assert.equal(await chosen.getAttribute('data-region'), String(index))
  }
  const b = await chosen.boundingBox()
  await p.mouse.move(x + 15, y)
  await p.mouse.down()
  await p.mouse.move(x + 45, y, {steps:4})
  await p.mouse.up()
  assert.equal(await chosen.getAttribute('data-region'), '1')
  assert.ok((await chosen.boundingBox()).x > b.x + 28)
  await p.mouse.click(x,y)
  assert.equal(await chosen.getAttribute('data-region'), '3')
  const handle = await chosen.locator('[data-handle="se"]').boundingBox()
  const before = await chosen.boundingBox()
  await p.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2)
  await p.mouse.down()
  await p.mouse.move(handle.x + 25, handle.y + 25, {steps: 3})
  await p.mouse.up()
  assert.ok((await chosen.boundingBox()).width > before.width + 15)
  await p.getByTitle('Undo', {exact:true}).click()
  assert.deepEqual(await chosen.boundingBox(), before)
  await p.mouse.click(paper.x + 5, paper.y + 5)
  assert.equal(await chosen.count(), 0)
  assert.equal(await p.locator('.region-pop[open]').count(), 0)
  assert.deepEqual(errors, [])
})

test('editor: tablet taps cycle even when handles cover a tiny object and list rows stay accessible', async t => {
  const { p, errors } = await fixture(t, {}, true)
  await p.setViewportSize({width: 1180, height: 800})
  await p.getByText('Layout tools').tap()
  const elements = [[0,0,1000,1000], [495,495,505,505]]
    .map((bbox, i) => ({bbox, type:'obj', desc:'Object ' + i}))
  await p.setInputFiles('input[accept=".json"]', {
    name:'tiny.json', mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify({high_level_description:'Tiny detail',elements})),
  })
  await p.waitForSelector('.box')
  const rows = p.locator('.layers button')
  await rows.first().tap()
  await rows.last().tap()
  const paper = await p.locator('.paper').boundingBox()
  for (const index of [1,0,1]) {
    await p.touchscreen.tap(paper.x + paper.width / 2, paper.y + paper.height / 2)
    await p.locator('.region-pop[open]').waitFor()
    assert.equal(await p.locator('.box.chosen').getAttribute('data-region'), String(index))
  }
  assert.deepEqual(errors, [])
})

test('embedded Studio keeps navigation, jobs and media under its same-origin mount', async t => {
  const {p, errors, jobs} = await fixture(t)
  const html = (await readFile('dist/index.html','utf8')).replaceAll('="/assets/', '="/api/studio/assets/')
  const requests = []
  await p.route('**/*', async r => {
    const url = new URL(r.request().url())
    if (url.pathname === '/host') return r.fulfill({contentType:'text/html', body:'<iframe style="width:1200px;height:780px" src="/api/studio/"></iframe>'})
    requests.push(url.pathname)
    if (url.pathname === '/api/studio/') return r.fulfill({contentType:'text/html',body:html})
    url.pathname = url.pathname.replace(/^\/api\/studio\//,'/')
    return r.fallback({url:url.href})
  })
  await p.goto('http://127.0.0.1:8147/host')
  const studio = p.frameLocator('iframe')
  await studio.locator('#run').click()
  await studio.locator('#image').waitFor()
  assert.equal(jobs.length,1)
  await studio.locator('a[href="/api/studio/gallery"]').click()
  await studio.locator('.desk-card-image').first().waitFor()
  await p.evaluate(()=>document.querySelector('iframe').contentWindow.postMessage({studioPage:'/'},location.origin))
  await studio.locator('#run').waitFor()
  assert.deepEqual(requests.filter(path=>!path.startsWith('/api/studio/')),[])
  assert.deepEqual(errors,[])
})

async function referenceCaption(p) {
  await p.setInputFiles('input[type=file]', ['first.png', 'second.png'].map(name =>
    ({ name, mimeType: 'image/png', buffer: png })))
  await p.waitForSelector('img[alt="Reference preview"]')
  await p.getByLabel('Preview reference').selectOption('1')
  const src = await p.locator('.desk-reference-picture img').last().getAttribute('src')
  assert.equal(await p.locator('img[alt="Reference preview"]').getAttribute('src'), src)
  await p.getByRole('button', { name: 'Enhance', exact: true }).click()
  await p.fill('#expanded-prompt', JSON.stringify({
    instruction_caption: { high_level_instruction: 'Add a flower beside the square',
      content_change_instructions: [{ desc: 'Add a flower', bbox: [600, 650, 850, 900] }],
      content_that_stay_the_same: [{ desc: 'Orange square', bbox: [100, 100, 900, 900] }] },
  }))
  return src
}

test('match existing objects on the chosen reference, preserve additions and undo independently', async t => {
  const { p, errors } = await fixture(t)
  const src = await referenceCaption(p)
  await p.getByRole('button', { name: 'Apply layout' }).click()
  await p.waitForSelector('.paper .layout-reference')
  assert.equal(await p.locator('.layout-reference').getAttribute('src'), src)
  const boxes = () => p.locator('.box').evaluateAll(nodes => nodes.map(n => n.style.left))
  await p.getByText('Matched 1 of 2 boxes', {exact:false}).waitFor()
  assert.deepEqual(await boxes(), ['65%', '12.5%'])
  await p.click('[title="Undo"]')
  assert.deepEqual(await boxes(), ['65%', '10%'])
  await p.click('[title="Redo"]')
  assert.deepEqual(await boxes(), ['65%', '12.5%'])
  assert.deepEqual(errors, [])
})

test('opt out of automatic matching and ignore a late manual match after editing', async t => {
  const { p, errors } = await fixture(t)
  await referenceCaption(p)
  await p.getByLabel('Match boxes to the reference image').uncheck()
  await p.getByRole('button', { name: 'Apply layout' }).click()
  await p.waitForSelector('.layout-reference')
  let release
  const pause = new Promise(resolve => { release = resolve })
  await p.route('**/v1/images/ground', async r => { await pause; await r.fallback() })
  const pending = p.waitForRequest(r => r.url().endsWith('/v1/images/ground'))
  await p.click('summary[aria-label="Layout"]')
  await p.getByText('Match boxes to reference').click()
  await pending
  await p.fill('#prompt', 'Keep my later edit')
  release()
  await p.getByText('Layout changed · kept your edits').waitFor()
  assert.equal(await p.locator('.box').last().evaluate(n => n.style.left), '10%')
  assert.deepEqual(errors, [])
})

test('Match size snaps a non-grid upload in both editors and submits the custom dimensions', async t => {
  const { p, jobs, errors } = await fixture(t)
  const base64 = await p.evaluate(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 1001
    canvas.height = 753
    return canvas.toDataURL().split(',')[1]
  })
  await p.setInputFiles('input[type=file]', { name: 'custom.png', mimeType: 'image/png', buffer: Buffer.from(base64, 'base64') })
  for (const layout of [false, true]) {
    if (layout) {
      await p.getByText('Layout tools').click()
      await p.getByLabel('Width', {exact:true}).fill('1024')
    }
    await p.getByRole('button', {name:'Match size'}).click()
    assert.equal(await p.getByLabel('Width', {exact:true}).inputValue(), '1008')
    assert.equal(await p.getByLabel('Height', {exact:true}).inputValue(), '752')
    assert.equal(await p.getByLabel('Aspect ratio').inputValue(), '-1')
  }
  await p.click('#run')
  await waitForResults(p, 1)
  assert.deepEqual([jobs[0].width, jobs[0].height], [1008, 752])
  assert.deepEqual(errors, [])
})

test('Match size also supplies an encodable request copy for a tiny reference', async t => {
  const { p, jobs } = await fixture(t)
  await p.setInputFiles('input[type=file]', {name:'tiny.png', mimeType:'image/png', buffer:png})
  await p.getByRole('button', {name:'Match size'}).click()
  await p.click('#run')
  await waitForResults(p, 1)
  const copy = Buffer.from(jobs[0].reference_png[0], 'base64')
  assert.deepEqual([jobs[0].width, jobs[0].height, copy.readUInt32BE(16), copy.readUInt32BE(20)], [256, 256, 256, 256])
})

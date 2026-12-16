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
async function fixture(t, profiles = {}) {
  const b = await chromium.launch({ args: ['--disable-gpu'] })
  t.after(() => b.close())
  const p = await b.newPage({ viewport: { width: 1440, height: 910 } })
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
          width: 1,
          height: 1,
          bytes: Buffer.from(base64, 'base64').length,
          created: Date.now(),
        }
        references.set(id, row)
        return r.fulfill({ json: row })
      }
      if (path.endsWith('/remove-reference')) references.delete(id)
      if (path.endsWith('/remove')) records.delete(id)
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
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
  assert.equal(jobs.length, 2)
  assert(!('cache_threshold' in jobs[1]))
  assert.deepEqual(errors, [])
})

test('draw, resize, edit, reorder and undo, then render and reuse exactly', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.click('a[href="/layout"]')
  assert.equal(await p.locator('footer.ed-toolbar,.json-dialog').count(), 0)
  assert.equal(await p.getByText('Export JSON', { exact: true }).count(), 1)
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
  await p.mouse.move(corner.x + 5, corner.y + 5)
  await p.mouse.down()
  await point(0.9, 0.4)
  await p.mouse.up()
  await p.click('[title="Duplicate region"]')
  await p.click('[title="Move earlier"]')
  await p.click('[title="Undo"]')
  await p.click('[title="Undo"]')
  assert.equal(await p.locator('.box').count(), 1)
  await p.click('.ed-toolbar .btn-primary')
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
  await p.click('.desk-card-actions button')
  await p.click('.desk-card-image')
  await p.click('.desk-viewer .star:nth-of-type(4)')
  await p.keyboard.press('Escape')
  await p.waitForSelector('.desk-card-rating')
  assert.equal(await p.locator('.desk-card-rating').innerText(), '★★★★')
  await p.reload()
  await p.waitForSelector('.desk-card-rating')
  assert.equal(await p.locator('.desk-card-rating').innerText(), '★★★★')
  assert.equal(
    await p.locator('.desk-card-actions button').first().getAttribute('aria-pressed'),
    'true'
  )
  await p.click('[data-image-action=reuse]')
  assert.equal(await p.inputValue('#seed'), req.seed)
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 3)
  assert.equal(jobs.length, 4)
  await p.click('.desk-result [data-image-action=edit]')
  await p.waitForFunction(() => document.querySelectorAll('.desk-reference-picture').length === 1)
  assert.deepEqual(errors, [])
})
test('desktop and mobile studio, gallery and editor fit their viewport', async (t) => {
  const { p, errors } = await fixture(t)
  for (const width of [340, 390, 800, 1024, 1440]) {
    await p.setViewportSize({ width, height: 830 })
    for (const path of ['/layout', '/gallery', '/']) {
      await p.click('a[href="' + path + '"]')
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
  await p.getByText('Enhance', { exact: true }).click()
  assert.equal((await call).postDataJSON().mode, 'speed')
  await p.waitForSelector('#expanded-prompt')
  assert.equal(await p.inputValue('#prompt'), original)
  assert.match(await p.inputValue('#expanded-prompt'), /Sunset/)
  assert.match(await p.locator('.desk-expansion-dialog').innerText(), /50.0 tokens\/s/)
  assert.match(await p.locator('.desk-expansion-dialog').innerText(), /Speed · INT8 × BF16/)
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
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
  await p.click('.filmstrip button:last-child')
  await p.click('.desk-result [data-image-action=reuse]')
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
  await p.getByText('Enhance', { exact: true }).click()
  await p.fill('#expanded-prompt', caption)
  await p.locator('dialog').getByText('Design layout', { exact: true }).click()
  await p.waitForSelector('.paper')
  await p.getByText(/Suggested positions/).waitFor()
  assert.equal(await p.locator('.layers button').count(), 2)
  assert.equal(await p.getByLabel('Background').inputValue(), 'Navy')
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'ORBIT')
  await p.getByLabel('Exact text').fill('ORBIT 42')
  await p.locator('#resolution').press('ArrowLeft')
  await p.click('a[href="/"]')
  assert.equal(await p.inputValue('#prompt'), caption)
  await p.locator('.desk-controls').getByText('Design layout', { exact: true }).click()
  await p.reload()
  await p.getByLabel('Exact text').waitFor()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'ORBIT 42')
  await p.locator('.ed-toolbar .btn-primary').click()
  assert.equal(await p.inputValue('#prompt'), 'A book cover')
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].width, 1280)
  assert.equal(jobs[0].height, 720)
  assert.equal(jobs[0].structured.elements[0].text, 'ORBIT 42')
  assert.equal(jobs[0].structured.elements[1].bbox.length, 4)
  assert.deepEqual(errors, [])
})

test('Use prompt then Design layout imports edited JSON and supports undo', async (t) => {
  const { p, errors } = await fixture(t)
  await p.getByText('Enhance', { exact: true }).click()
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
  await p.getByText('Use prompt', { exact: true }).click()
  await p.locator('.desk-controls').getByText('Design layout', { exact: true }).click()
  await p.waitForSelector('.paper')
  assert.equal(await p.getByLabel('Background').inputValue(), 'Gold')
  assert.equal(await p.locator('.box').count(), 1)
  await p.click('[title="Undo"]')
  assert.equal(await p.locator('.box').count(), 3)
  await p.click('[title="Redo"]')
  assert.equal(await p.locator('.box').count(), 1)
  assert.deepEqual(errors, [])
})

test('the Layout tab imports a changed caption and keeps the last layout on invalid JSON', async (t) => {
  const { p, errors } = await fixture(t)
  for (const value of ['First', 'Second', '{invalid']) {
    await p.locator('#prompt').fill(
      value.startsWith('{')
        ? value
        : JSON.stringify({
            high_level_description: value,
            compositional_deconstruction: { background: value, elements: [] },
          })
    )
    await p.click('a[href="/layout"]')
    await p.waitForSelector('.paper')
    assert.equal(
      await p.getByLabel('Background').inputValue(),
      value === 'First' ? 'First' : 'Second'
    )
    assert.equal(await p.locator('.box').count(), 0)
    if (value.startsWith('{')) await p.getByText(/Invalid prompt JSON/).waitFor()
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
  await p.locator('.desk-controls').getByText('Design layout', { exact: true }).click()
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
  await p.click('[title="Undo"]')
  await p.getByText(/Source · 125, 125/).waitFor()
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
  await p.getByText('Edit from original ↗').click()
  assert(await p.getByLabel('Keep moved details').isChecked())
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.locator('.desk-controls').getByText('Edit layout', { exact: true }).click()
  await p.getByText('Generate from layout ↗').click()
  assert(await denoise.isDisabled())
  assert.equal(await denoise.inputValue(), '1')
  assert.equal(await p.locator('.desk-reference-picture img').count(), 0)
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 3)
  assert.equal(jobs[2].denoise, 1)
  assert.deepEqual(jobs[2].structured, jobs[1].structured)
  for (const key of ['init_png', 'reference_png', 'noise_mask_png', 'mask_png', 'snapback'])
    assert(!(key in jobs[2]))
  await p.locator('.desk-controls').getByText('Edit layout', { exact: true }).click()
  await p.getByText('Edit from original ↗').click()
  await denoise.fill('0.45')
  await p.locator('.desk-controls').getByText('Edit layout', { exact: true }).click()
  await p.getByText('Layout only', { exact: true }).click()
  await p.getByText('Generate from layout ↗').click()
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
  await p.click('[data-image-action="layout"]')
  await p.waitForSelector('.box.located')
  await p.click('a[href="/"]')
  await p.fill('#prompt', caption('Blue triangle'))
  await p.locator('.desk-controls').getByText('Design layout', { exact: true }).click()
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
  await p.getByText('Edit from original ↗').click()
  assert.equal(await p.getByLabel('Keep moved details').isChecked(), false)
  await p.getByText(/Automatic mask · New positions/).waitFor()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.getByText('Edit from original ↗').click()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 3)
  assert.deepEqual(jobs[2], jobs[1])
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
  await p.click('a[href="/layout"]')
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
  await p.click('[title="Undo"]')
  assert.equal(await p.locator('.link-summary').count(), 0)
  await p.click('[title="Redo"]')
  await p.waitForSelector('.link-summary')
  await p.click('[title="Move earlier"]')
  assert.equal(await target.inputValue(), '1')
  await p.click('[title="Move later"]')
  assert.equal(await target.inputValue(), '0')
  await p.getByText('Refresh with Qwen', { exact: true }).click()
  await p.waitForFunction(() => !sessionStorage.getItem('imagen.relate'))
  assert.deepEqual(requests[1], requests[0])
  await p.getByText('Generate from layout ↗').click()
  await p.click('#run')
  await p.waitForSelector('#image')
  const expected = structuredClone(layoutForLinks)
  expected.high_level_description += '\n' + additions.scene
  expected.elements[0].desc += '\n' + additions.target
  expected.elements[1].desc += '\n' + additions.subject
  assert.deepEqual(jobs[0].structured, expected)
  await p.click('[data-image-action=reuse]')
  await p.locator('.desk-controls').getByText('Edit layout', { exact: true }).click()
  await layers.nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  await p.click('[title="Duplicate region"]')
  assert.equal(await target.inputValue(), '-1')
  await p.click('[title="Undo"]')
  await layers.first().click()
  assert.equal(await target.count(), 0)
  await p.click('[title="Delete region"]')
  assert.equal(await p.locator('.link-badge').count(), 0)
  await p.click('[title="Undo"]')
  await layers.nth(1).click()
  await p.getByText('Unlink', { exact: true }).click()
  await p.getByText('Generate from layout ↗').click()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.click('a[href="/"]')
  wait(false)
  await p.waitForFunction(() => !sessionStorage.getItem('imagen.relate'))
  await p.click('a[href="/layout"]')
  await p.locator('.layers button').nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  assert.deepEqual(errors, [])
})

test('semantic ranking searches pixels across prompts without storing images locally', async (t) => {
  const { p, errors } = await fixture(t)
  await p.fill('#prompt', 'A pink cone on a hat')
  await p.click('#run')
  await p.waitForSelector('.filmstrip img')
  await p.fill('#prompt', 'A blue lake')
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
  await p.click('a[href="/gallery"]')
  const search = p.getByRole('searchbox')
  await search.fill('Mann mit Partyhut')
  await p.getByText('No images in this view').waitFor()
  await p.getByText('Semantic', { exact: true }).click()
  await p.getByText(/Best matches first/).waitFor()
  assert.match(await p.locator('.desk-card-title').first().innerText(), /pink cone/)
  await p.getByText('Semantic', { exact: true }).click()
  assert.equal(await p.locator('.desk-card-title').count(), 0)
  assert.deepEqual(await p.evaluate(() => indexedDB.databases()), [])
  assert.deepEqual(errors, [])
})

test('history follows the selected recipe and protects drafts from late completions', async (t) => {
  const { p, jobs, pause, errors } = await fixture(t)
  const waitImages = (count) =>
    p.waitForFunction((n) => document.querySelectorAll('.filmstrip img').length === n, count)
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
  await p.click('.filmstrip button:last-child')
  assert.equal(await p.inputValue('#prompt'), 'A red boat at sunset')
  await p.click('.desk-result [data-image-action=reuse]')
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
  await p.getByText('Generate from layout ↗').click()
  await p.fill('#seed', '1977')
  await p.selectOption('#sampler', 'heun')
  await p.click('#run')
  await p.waitForSelector('#image')
  const original = structuredClone(jobs[0])
  await p.getByText('Return to text').click()
  await p.fill('#prompt', 'A second job')
  await p.fill('#seed', '42')
  await p.selectOption('#sampler', 'euler')
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
  recent.length = 0
  await p.reload()
  await p.waitForSelector('#run:enabled')
  await p.getByRole('button', { name: 'Server queue' }).click()
  assert.equal(await p.locator('#job-queue .desk-job').count(), 2)
  await p.locator('.desk-job').filter({ hasText: 'Seed 1977' }).getByText('Layout').click()
  await layers.nth(1).click()
  assert.equal(await rel.inputValue(), 'Worn on head')
  assert.equal(await p.getByLabel('Width', { exact: true }).first().inputValue(), '768')
  await layers.nth(2).click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'OPEN')
  await p.getByLabel('Exact text').fill('CLOSED')
  await p.getByText('Generate from layout ↗').click()
  assert.equal(jobs.length, 2)
  assert.equal(await p.inputValue('#seed'), '1977')
  assert.equal(await p.inputValue('#sampler'), 'heun')
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 3)
  const changed = structuredClone(original)
  changed.structured.elements[2].text = 'CLOSED'
  assert.deepEqual(jobs[2], changed)
  await p.reload()
  await p.click('.filmstrip button:last-child')
  await p.click('[data-image-action=layout]')
  await layers.nth(2).click()
  assert.equal(await p.getByLabel('Exact text').inputValue(), 'OPEN')
  await p.getByText('Generate from layout ↗').click()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 4)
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
  assert.equal(await p.locator('.ed-left textarea').first().inputValue(), 'A teal teapot')
  await p.locator('.ed-left textarea').first().fill('A gold teapot')
  await p.getByText('Keep inputs ↗').click()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
  assert.equal(jobs[1].init_png, jobs[0].init_png)
  assert.equal(jobs[1].denoise, 0.45)
  assert.equal(jobs[1].structured.high_level_description, 'A gold teapot')
  assert.equal(jobs[0].prompt, 'A teal teapot')
  assert.deepEqual(errors, [])
})

test('submit the 4096 square preset and enforce the output limit on both sliders', async (t) => {
  const { p, jobs, errors } = await fixture(t)
  await p.fill('#prompt', 'A glacier lake')
  await p.getByLabel('Aspect ratio').selectOption({ label: '1:1' })
  await p.locator('#resolution').press('End')
  assert.equal(await p.getByLabel('Width', { exact: true }).inputValue(), '4096')
  assert.equal(await p.getByLabel('Height', { exact: true }).inputValue(), '4096')
  await p.getByText(/Tiled VAE/).waitFor()
  await p.locator('.desk-controls').getByText('Design layout', { exact: true }).click()
  await p.getByLabel('Canvas presets').selectOption('2048x2048')
  assert.equal(await p.getByText(/Tiled VAE/).count(), 0)
  await p.getByLabel('Canvas presets').selectOption('4096x4096')
  await p.locator('#resolution').press('End')
  await p.locator('.ed-toolbar .btn-primary').click()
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
  assert.match(await p.inputValue('#prompt'), /<ref_image_1>/)
  await p.click('#run')
  await p.waitForSelector('#image')
  assert.equal(jobs[0].model, 'flux3')
  assert.equal(jobs[0].reference_png.length, 2)
  assert.equal(jobs[0].init_png, undefined)
  await p.fill('#prompt', 'A lighthouse')
  await p.click('a[href="/layout"]')
  await p.getByLabel('Canvas presets').selectOption('4096x4096')
  await p.getByText('Generate from layout', { exact: false }).first().click()
  await p.click('#run')
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  await p.click('a[href="/layout"]')
  const view = p.getByLabel('Layout view')
  await view.selectOption('1')
  await p.locator('.ed-tools button').nth(2).click()
  const box = await p.locator('.paper').boundingBox()
  const point = (x, y) => p.mouse.move(box.x + box.width * x, box.y + box.height * y)
  await point(0.1, 0.1)
  await p.mouse.down()
  await point(0.4, 0.4)
  await p.mouse.up()
  await view.selectOption('-1')
  await p.getByLabel('X', {exact:true}).fill('512')
  await p.getByLabel('X', {exact:true}).press('Tab')
  await p.getByText('Keep inputs', {exact:false}).first().click()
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
  await p.waitForFunction(() => document.querySelectorAll('.filmstrip img').length === 2)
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
  assert.equal(await p.locator('a[href="/layout"]').count(), 1)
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

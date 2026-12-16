// SPDX-License-Identifier: Apache-2.0
// Check the text-only B70 replay against the pinned model inventories.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

const [binary, manifest, archive] = process.argv.slice(2)
assert(archive, 'usage: node tests/b70_memory.mjs BINARY IDEOGRAM_MANIFEST B70_REPLAY_DIR [--caps]')
const read = path => JSON.parse(readFileSync(path))
for (const {job, manifest: file} of read(join(archive, 'manifest.json')).cases) {
  if (job.model === 'ideogram') continue
  const path = join(dirname(manifest), file)
  const plan = JSON.parse(execFileSync(binary, ['plan', path]))
  const {profile} = read(path)
  for (const mode of ['quality', 'speed']) {
    const name = job.model + '-' + mode
    const [row] = read(join(archive, name, 'report.json')).results
    assert.equal(row.vae_tiles, 1)
    const pixels = row.width * row.height
    const anima = job.model === 'anima'
    assert.equal(row.vae_workspace_pixels, anima ? Math.max(pixels, 120 * 120 * 2048 * 7 / 128) : pixels)
    const workspace = anima ? row.vae_workspace_pixels * 128 * 2 * 3 : pixels * (512 * 3 + 8) + 4096
    // Both the pinned request and the fixture fit in the resident encoder arena.
    if (!anima) assert(row.token_ids.length <= 240 && plan.encoder_scratch_bytes === 0)
    const expected = plan[mode + '_budget_bytes'] - profile.reserve_bytes - plan.workspace_bytes + workspace
    assert.equal(row.peak_device_bytes, expected, name)
    console.log(name, expected, 'bytes matched')
  }
}

// A capped B70 checks admission without claiming G21 hardware validation.
if (process.argv.includes('--caps')) {
  const generate = (cap, mode) => {
    const dir = join(archive, 'cap-' + cap + '-' + mode)
    execFileSync(binary, ['generate', manifest, '@embedded', dir, '--jobs', join(archive, 'anima.json'), '--mode', mode],
      {env:{...process.env, XE_VRAM_CAP_GIB:String(cap)}, stdio:['ignore','ignore','pipe']})
    return read(join(dir, 'report.json')).results[0]
  }
  for (const mode of ['quality','speed']) {
    const expected = read(join(archive, 'anima-' + mode, 'report.json')).results[0]
    const row = generate(12, mode)
    assert.equal(row.rgb_sha256, expected.rgb_sha256)
    assert.equal(row.peak_device_bytes, expected.peak_device_bytes)
  }
  assert.throws(() => generate(5, 'quality'), e =>
    e.status === 1 && e.stderr.toString().includes('Insufficient device memory for Anima Turbo'))
  console.log('Anima 12 GiB cap matched both profiles, 5 GiB rejected')
}

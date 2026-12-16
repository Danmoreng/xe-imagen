// SPDX-License-Identifier: Apache-2.0
// Replay frozen inputs in fresh processes. Keep PNGs and full reports outside git.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { dirname, join } from 'node:path'

const args = process.argv.slice(2)
const original = args[0] === '--original'
if (original) args.shift()
const [binary, manifest, directory] = args
const checkOnly = binary === '--check'
const archive = checkOnly ? manifest : directory
assert(archive, 'usage: node tests/b70.mjs [--original] BINARY IDEOGRAM_MANIFEST NEW_DIRECTORY | --check ARCHIVE')
const fixture = JSON.parse(readFileSync(new URL('fixtures/b70.json', import.meta.url)))
assert.deepEqual(fixture.cases.map(c => c.job.model), ['anima', 'flux3', 'ideogram'])
// Numerical fixes get a separately reviewed set of exact RGB targets.
// Keep inputs, noise and timing comparisons anchored to the original capture.
if (!original) {
  const numeric = JSON.parse(readFileSync(new URL('fixtures/b70-numeric.json', import.meta.url)))
  assert.equal(numeric.base_commit, fixture.commit)
  fixture.rgb_reference = numeric
}
if (!checkOnly) {
  mkdirSync(archive)
  writeFileSync(join(archive, 'manifest.json'), JSON.stringify(fixture, null, 2) + '\n')
}
for (const { job, profiles, manifest: file, manifest_sha256 } of fixture.cases) {
  const input = join(archive, job.model + '.json')
  if (!checkOnly) {
    const path = job.model === 'ideogram' ? manifest : join(dirname(manifest), file)
    assert.equal(createHash('sha256').update(readFileSync(path)).digest('hex'), manifest_sha256, file)
    writeFileSync(input, JSON.stringify([job], null, 2) + '\n')
  }
  for (const mode of ['quality', 'speed']) {
    const name = job.model + '-' + mode
    const output = join(archive, name)
    if (!checkOnly) {
      execFileSync(binary, ['generate', manifest, '@embedded', output, '--jobs', input, '--mode', mode],
        { stdio: ['ignore', 'ignore', 'inherit'] })
    }
    const report = JSON.parse(readFileSync(join(output, 'report.json')))
    assert.equal(report.complete, true, name)
    assert.equal(report.results.length, 1)
    const [row] = report.results
    if (!original && !checkOnly) {
      assert.equal(row.profile, mode)
      assert.equal(row.precision, mode === 'quality' ? 'bf16' : 'bf16+int8')
      assert.equal(row.full_network, !row.skipped_blocks)
      const depth = {anima:28, ideogram:34, flux3:38}[job.model]
      assert.equal(row.transformer_blocks + row.skipped_blocks, depth*row.denoiser_calls)
      if (mode === 'quality') {
        assert.deepEqual(row.approximations, [])
        assert.equal(row.int8_steps, 0)
        assert(row.full_network)
      } else {
        assert(row.approximations.includes('w8a8'))
        assert(row.int8_steps > 0 && row.int8_steps <= row.denoiser_calls)
      }
    }
    const expected = { ...profiles[mode] }
    if (!original) expected.rgb_sha256 = fixture.rgb_reference.rgb_sha256[name]
    for (const [key, value] of Object.entries({ ...job, render_mode: mode }))
      assert.equal(row[key], value, name + ' ' + key)
    for (const key of ['noise_sha256', 'rgb_sha256']) {
      assert.match(expected[key], /^[a-f0-9]{64}$/)
      assert.equal(row[key], expected[key], name + ' ' + key)
    }
    const deltas = {}
    for (const key of ['through_png_s', 'denoise_ms', 'peak_device_bytes']) {
      assert(Number.isFinite(row[key]) && row[key] > 0 && expected[key] > 0, name + ' ' + key)
      deltas[key] = row[key] - expected[key]
    }
    console.log(name, 'RGB matched, change from baseline', deltas)
  }
}

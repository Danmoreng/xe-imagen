// SPDX-License-Identifier: Apache-2.0
// CPU-only. Requires prepared tokenizers, no model weights or GPU.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'

const [binary, manifest] = process.argv.slice(2)
assert(binary && manifest, 'Pass the xe-imagen executable and primary model manifest')
const inspect = (prompt, ...args) => JSON.parse(execFileSync(binary, [
  'inspect', manifest, '--model', 'anima', '--prompt', prompt, ...args,
], { encoding: 'utf8' }))

// ComfyUI 35415aed11de69d5aee991790e29648e3dabfacd, AnimaTokenizer.
for (const [prompt, qwen, t5, weights] of [
  ['A bright red cat.', [32,9906,2518,8251,13], [71,2756,1131,1712,5,1]],
  ['東京, hello world!', [102356,46553,11,23811,1879,0], [3,2,6,21820,296,55,1]],
  ['blue, sky, a (watercolor:1.2) bird', [12203,11,12884,11,264,220,12987,3423,11958],
    [1692,6,5796,6,3,9,27610,5963,1], [1,1,1,1,1,1,1.2,1,1]],
]) {
  const row = inspect(prompt)
  assert.deepEqual(row.token_ids, qwen)
  assert.deepEqual(row.t5_token_ids, t5)
  assert.deepEqual(row.t5_weights.map(Math.fround), (weights ?? t5.map(() => 1)).map(Math.fround))
}

const load = name => JSON.parse(readFileSync(new URL('../benchmarks/' + name + '.json', import.meta.url)))
const [scene] = load('anima')
const graph = load('anima-comfy-api')
const input = id => graph[id].inputs
assert.equal(input(2).text, scene.prompt)
assert.equal(input(5).width, scene.width)
assert.equal(input(5).height, scene.height)
assert.equal(input(5).length, 1)
assert.equal(input(6).noise_seed, scene.seed)
assert.equal(input(7).sampler_name, scene.sampler)
assert.equal(input(8).scheduler, scene.scheduler)
assert.equal(input(8).steps, scene.steps)
assert.equal(input(8).denoise, 1)
assert.equal(graph[4].class_type, 'BasicGuider')
const example = inspect(scene.prompt, '--seed', '42', '--width', '384', '--height', '256', '--steps', '8')
assert.equal(example.cfg, 1)
assert.equal(example.encoder_mode, 'tiled')
assert.equal(example.encoder_activations, 'fp32')
assert.equal(example.noise_sha256, 'aca807638627956ff9d51ebdb953c9f2ef5782b0dc2c1d8bfc7e25ff007f7b10')
assert.deepEqual(example.sigmas.map(Math.fround), [1,21/22,9/10,5/6,3/4,9/14,1/2,3/10,0].map(Math.fround))
console.log('Anima token streams, prompt weights, noise, schedule and reference graph passed.')

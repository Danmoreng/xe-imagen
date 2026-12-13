// SPDX-License-Identifier: Apache-2.0
// Invalid probes must fail before model discovery or GPU allocation.
import { spawnSync } from 'node:child_process'
import assert from 'node:assert/strict'

const binary = process.argv[2]
function reject(count, expected, ...args) {
  const result = spawnSync(binary, [
    'bench-sampling', 'unused.json', '@embedded', count, '--prompt', 'lake', ...args
  ], { encoding: 'utf8' })
  assert.equal(result.status, 1)
  assert.match(result.stderr, expected)
}
for (const value of ['0', '-1', '1.5', '12xyz'])
  reject(value, /positive sampling count/)
reject('3', /exceeds the schedule/, '--steps', '2')
reject('1', /Euler job/, '--sampler', 'heun')
reject('1', /CFG 1/, '--cfg', '3')
reject('1', /standalone Speed/, '--reuse-steps', '[2]')
reject('1', /nonadjacent/, '--mode', 'speed', '--reuse-steps', '[2,3]')
reject('1', /last Euler/, '--mode', 'speed', '--reuse-steps', '[12]')
reject('1', /requires Speed/, '--cache-threshold', '0.1')
reject('1', /adaptive or fixed/, '--mode', 'speed', '--cache-threshold', '0.1', '--reuse-steps', '[2]')

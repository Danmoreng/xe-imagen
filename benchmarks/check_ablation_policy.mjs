// SPDX-License-Identifier: Apache-2.0
// Check the selected policy against the independently measured arms, including
// the warmup. Use the same binary and kernel build for all three generations.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const [matrix, validated] = process.argv.slice(2)
assert(validated, 'node benchmarks/check_ablation_policy.mjs MATRIX VALIDATED_RUN')
const read = dir => {
  const report = JSON.parse(readFileSync(join(dir,'report.json')))
  assert(report.complete && report.results.length === 61)
  return report.results
}
const base = read(join(matrix,'speed'))
const trial = read(join(matrix,'int8'))
for (const [i,row] of read(validated).entries()) {
  const extended = row.scheduler === 'simple' && [6,16].includes(row.steps)
  const expected = extended ? trial[i] : base[i]
  assert.equal(row.anima_int8_policy,'validated')
  for (const key of ['name','seed','noise_sha256','sigmas','rgb_sha256','int8_steps','skipped_blocks',
                     'full_network','approximations']) assert.deepEqual(row[key],expected[key],row.name+' '+key)
}
console.log('PASS 61 Anima dispatch and RGB checks')

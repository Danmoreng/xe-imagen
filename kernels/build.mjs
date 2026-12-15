// SPDX-License-Identifier: Apache-2.0
// Adapted from the xe-serve kernel gate.
import { readFileSync, copyFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'

const targets = { anima: 14, ideogram46: 95, qwen4_vision: 7, qwen4_ops: 2, qwen4_i8_tiers: 1 }
const selected = (process.env.ONLY_STEMS || '').split(',').map(s => s.trim()).filter(Boolean)
for (const name of selected) if (!Object.hasOwn(targets, name)) throw Error('Unknown module ' + name)

function metadata(bin) {
  const b = readFileSync(bin)
  const u64 = i => Number(b.readBigUInt64LE(i))
  const section = i => u64(40) + b.readUInt16LE(58) * i
  const strings = u64(section(b.readUInt16LE(62)) + 24)
  for (let i = 0; i < b.readUInt16LE(60); i++) {
    const s = section(i), start = strings + b.readUInt32LE(s)
    if (b.toString('utf8', start, b.indexOf(0, start)) === '.ze_info') {
      return b.toString('utf8', u64(s + 24), u64(s + 24) + u64(s + 32))
    }
  }
  throw Error('Missing .ze_info in ' + bin)
}

for (const [stem, expected] of Object.entries(targets)) {
  if (selected.length && !selected.includes(stem)) continue
  const flags = '-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread' +
    (stem === 'qwen4_i8_tiers' ? ' -ze-opt-large-register-file' : '')
  for (const device of ['bmg_g21', 'bmg_g31']) {
    const name = stem + '_' + device
    execFileSync(process.env.OCLOC || 'ocloc', ['compile', '-file', stem + '.cl', '-device', device,
      '-64', '--format', 'zebin', '-output', name, '-output_no_suffix', '-out_dir', 'build', '-options', flags],
      { stdio: 'inherit' })
    const info = metadata('build/' + name + '.bin').split('kernels_misc_info:')[0]
    const kernels = new Set()
    for (const block of info.split(/^  - name:\s+/m).slice(1)) {
      const key = block.split(/\s/)[0]
      if (key === 'Intel_Symbol_Table_Void_Program') continue
      if (!/grf_count:\s+\d+/.test(block) || Number(block.match(/spill_size:\s+(\d+)/)?.[1] || 0))
        throw Error('Register check failed for ' + key)
      kernels.add(key)
    }
    if (kernels.size !== expected) throw Error(name + ' kernel count ' + kernels.size + ' expected ' + expected)
    copyFileSync('build/' + name + '.bin', name + '.bin')
    if (device === 'bmg_g21') copyFileSync('build/' + name + '.spv', stem + '.spv')
    console.log(name, kernels.size, 'kernels, zero spills')
  }
}

// SPDX-License-Identifier: Apache-2.0
import { readFileSync } from 'node:fs'

export const targets = { anima: 29, qwen4_vision: 7, qwen4_ops: 2, qwen4_i8_tiers: 2 }
export const entries = new Map()
const source = readFileSync(new URL('./entries.def',import.meta.url),'utf8')
for (const line of source.split('\n')) {
  if (!line || line.startsWith('//')) continue
  const match = line.match(/^XE_KERNEL\((\w+), (\w+)\)$/)
  if (!match || entries.has(match[2])) throw Error('Invalid kernel entry ' + line)
  const [,stem,name] = match
  entries.set(name,stem)
  targets[stem] = (targets[stem] || 0) + 1
}

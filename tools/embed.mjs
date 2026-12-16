// SPDX-License-Identifier: Apache-2.0
import { targets } from "../kernels/modules.mjs"
// Generate an immutable resource table. The linker stores the original bytes
// in .rodata. No unpacking, filesystem lookup or web root is needed at runtime.
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

const files = new Map([
  ['/index.html', 'web/dist/index.html'],
  ['/licenses/vue.txt', 'web/dist/.vite/license.md'],
  ['/licenses/bootstrap.txt', 'web/src/studio/Bootstrap-LICENSE.txt'],
  ['/licenses/notice.txt', 'NOTICE'],
  ['/licenses/bettersearch.txt', 'third_party/BetterSearch-LICENSE.txt'],
  ['/licenses/json.txt', 'third_party/json-LICENSE.txt'],
  ['/licenses/llama.txt', 'third_party/llama-LICENSE.txt'],
  ['/licenses/vision.txt', 'third_party/vision-dependencies-LICENSE.txt'],
  ['/licenses/apache.txt', 'LICENSE']
])
for (const asset of readdirSync('web/dist/assets').sort()) {
  if (!/^[\w-]+\.(js|css)$/.test(asset)) throw Error('Unsupported asset ' + asset)
  files.set('/assets/' + asset, 'web/dist/assets/' + asset)
}
for (const [,url] of readFileSync('web/dist/index.html','utf8').matchAll(/(?:src|href)="(\/[^"]+)"/g))
  if (!files.has(url)) throw Error('Missing asset ' + url)
for (const stem of Object.keys(targets))
  for (const suffix of ['_bmg_g21.bin','_bmg_g31.bin','.spv'])
    files.set('@embedded/' + stem + suffix, 'kernels/' + stem + suffix)
let source = '#include "assets.hpp"\n', entries = ''
for (const [name, path] of files) {
  const size = statSync(path).size
  if (!size) throw Error('Empty asset ' + path)
  const symbol = 'xe_asset_' + entries.split('\n').length
  source += 'extern "C" const char ' + symbol + '[];\n'
  const assembly = '.pushsection .rodata\n.balign 64\n.global ' + symbol + '\n' +
    symbol + ':\n.incbin ' + JSON.stringify(resolve(path)) + '\n.popsection\n'
  source += 'asm(' + JSON.stringify(assembly) + ');\n'
  entries += 'if (name == ' + JSON.stringify(name) + ') return {' + symbol + ',' + size + '};\n'
}
source += 'std::string_view xe2::embedded_asset(std::string_view name) {\n' + entries + 'return {};\n}\n'
writeFileSync(process.argv[2], source)

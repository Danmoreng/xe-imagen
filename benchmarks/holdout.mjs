// SPDX-License-Identifier: Apache-2.0
// The five original geometric test patterns emitted here are dedicated to
// the public domain under CC0-1.0. No fonts, remote assets or PRNG required.
import assert from 'node:assert/strict'
import { crc32, deflateSync } from 'node:zlib'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createHash } from 'node:crypto'

const suite = JSON.parse(readFileSync(new URL('holdout.json',import.meta.url)))
const [dir] = process.argv.slice(2)
assert(dir,'node benchmarks/holdout.mjs NEW_DIRECTORY')
mkdirSync(dir)
const navy=0x14344b, sky=0x8dd4e9, ivory=0xffedcd, red=0xe34132, leaf=0x2a7761
const circle = (x,y,r) => x*x+y*y < r*r
const patterns = {
  sunset:(x,y)=>y>650+(x-384)**2/1024 || y>770-x/3 ? navy : y>520+x/4 ? leaf :
    circle(x-380,y-345,140) ? 0xff922b : ivory,
  tiles:(x,y)=>circle(x-512,y-512,206) ? red : ((x>>7)^(y>>7))&1 ? navy : ivory,
  sail:(x,y)=>y>660 ? navy : y>605 && Math.abs(x-500)<220-(y-605) ? red :
    y>230 && y<590 && (x>500 && x<500+(y-230)*.62 || x<482 && x>482-(y-230)*.5) ? ivory : sky,
  fruit:(x,y)=>circle(x-515,y-570,257) ? red : circle(x-600,y-335,130) && circle(x-475,y-175,144) ?
    leaf : x>495 && x<515 && y>235 && y<350 ? navy : ivory,
  window:(x,y)=>Math.max(Math.abs(x-512),Math.abs(y-512))>430 ? ivory :
    Math.max(Math.abs(x-512),Math.abs(y-512))>382 || Math.min(Math.abs(x-512),Math.abs(y-512))<20 ? navy : sky
}
function u32(n) { const b=Buffer.alloc(4); b.writeUInt32BE(n); return b }
function chunk(name,data) {
  const block = Buffer.concat([Buffer.from(name),data])
  return Buffer.concat([u32(data.length),block,u32(crc32(block))])
}
const hashes = {}
for (const {name} of suite.edits) {
  const pixels=Buffer.alloc(1024*3073)
  for(let y=0;y<1024;++y) for(let x=0;x<1024;++x)
    pixels.writeUIntBE(patterns[name](x,y),y*3073+1+3*x,3)
  const png = Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
    chunk('IHDR',Buffer.concat([u32(1024),u32(1024),Buffer.from([8,2,0,0,0])])),
    chunk('IDAT',deflateSync(pixels)),chunk('IEND',Buffer.alloc(0))])
  writeFileSync(join(dir,name+'.png'),png)
  hashes[name] = createHash('sha256').update(pixels).digest('hex')
}
function save(name,rows) { writeFileSync(join(dir,name+'.json'),JSON.stringify(rows,null,2)+'\n') }
save('scanline_sha256',hashes)
for (const model of ['ideogram','anima','flux3']) {
  const jobs = suite.text.map(({name,prompt,seed})=>({model,name,prompt,seed,width:1024,height:1024}))
  if (model!=='anima') jobs.push(...suite.edits.map(job=>({...job,model,width:1024,height:1024,reference:[job.name+'.png']})))
  save(model,jobs)
}

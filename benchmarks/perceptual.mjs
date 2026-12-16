// SPDX-License-Identifier: Apache-2.0
// Usage: node perceptual.mjs SSIM PAIRS.json NEW_RESULT.json
// Each pair has reference, candidate, name and optional expected text (ocr).
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'

function characterError(expected, actual) {
  const target=Array.from(expected)
  let row=target.map((_,i)=>i+1)
  row.unshift(0)
  for (const ch of actual) {
    const next=[row[0]+1]
    for (let j=0;j<target.length;++j)
      next.push(Math.min(row[j+1]+1,next[j]+1,row[j]+Number(target[j]!==ch)))
    row=next
  }
  return row[target.length]/target.length
}

const [ssim, input, output] = process.argv.slice(2)
assert(output,'expected SSIM PAIRS.json NEW_RESULT.json')
const pairs=JSON.parse(readFileSync(input))
assert(Array.isArray(pairs) && pairs.length>0)
const paths=pairs.map(p=>[p.reference,p.candidate].map(x=>resolve(dirname(input),x)))
const rows=paths.map(([a,b],i)=>{
  const {name,ocr} = pairs[i]
  const row = {name,...JSON.parse(execFileSync(ssim,[a,b,'--json','--multiscale']))}
  if (ocr) {
    const normalize=s=>s.toUpperCase().replace(/\s+/gu,' ').trim()
    assert(normalize(ocr).length)
    row.ocr_expected=ocr
    for (const [label,path] of [['reference',a],['candidate',b]]) {
      const text=execFileSync('tesseract',[path,'stdout','-l','eng','--psm','11'],{encoding:'utf8'})
      row[label+'_ocr']=normalize(text)
      row[label+'_cer']=characterError(normalize(ocr),normalize(text))
      row[label+'_contains_text']=normalize(text).includes(normalize(ocr))
    }
  }
  return row
})
// Load the calibrated network once. Keep evaluation off the measured GPU.
const code = `
import json,sys,torch,lpips,numpy as np
from PIL import Image
torch.set_num_threads(4)
metric=lpips.LPIPS(net="squeeze",version="0.1",verbose=False).eval()
def load(path):
    with Image.open(path) as image:
        return torch.tensor(np.asarray(image.convert("RGB")),dtype=torch.float32).permute(2,0,1).unsqueeze(0)/255
with torch.inference_mode():
    print(json.dumps([metric(load(a),load(b),normalize=True).item() for a,b in json.load(sys.stdin)],allow_nan=False))
`
const scores=JSON.parse(execFileSync(process.env.PYTHON || 'python3',['-c',code],{input:JSON.stringify(paths)}))
assert.equal(scores.length,rows.length)
for (const [i,row] of rows.entries()) row.lpips_squeeze=scores[i]
writeFileSync(output,JSON.stringify(rows,null,2)+'\n',{flag:'wx'})

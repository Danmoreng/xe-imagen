// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {join} from 'node:path'

export function energyMonitor(device,root='/sys/class/drm') {
  const pci=device.match(/\[0\].*?pci=(0x[0-9a-f]+) /)?.[1]
  assert(pci && /support=(verified|experimental) /.test(device),'unsupported Level Zero device 0')
  const read=p=>readFileSync(p,'utf8').trim()
  const cards=readdirSync(root).filter(name=>{
    if(!/^card\d+$/.test(name)) return false
    const base=join(root,name,'device')
    try {
      return read(join(base,'vendor'))==='0x8086' && read(join(base,'device'))===pci
    } catch (error) {
      // Virtual and platform DRM devices need not expose PCI attributes.
      if(error.code==='ENOENT') return false
      throw error
    }
  })
  assert.equal(cards.length,1,'expected one DRM card matching Level Zero device 0')
  const dir=join(root,cards[0],'device','hwmon')
  const counters=[]
  for(const name of readdirSync(dir)) {
    const hw=join(dir,name)
    for(const file of readdirSync(hw))
      if(/^energy\d+_label$/.test(file) && read(join(hw,file))==='card')
        counters.push(join(hw,file.replace('_label','_input')))
  }
  assert.equal(counters.length,1,'expected one board energy counter')
  return counters[0]
}

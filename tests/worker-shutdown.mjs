// SPDX-License-Identifier: Apache-2.0
// A guard can hang before exec, outside the Studio worker's own alarm.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { existsSync, mkdtempSync, readdirSync, readlinkSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const cwd = mkdtempSync(join(tmpdir(), 'xe-shutdown-'))
const marker = join(cwd, 'pid')
writeFileSync(join(cwd, 'manifest.json'), '{}')
writeFileSync(join(cwd, 'guard'), `#!/bin/sh
trap '' TERM
echo $$ > pid
exec /bin/sleep 30
`, {mode: 0o700})
const server = spawn(resolve(process.argv[2]), ['serve', '--manifest', 'manifest.json',
  '--port', '0', '--guard', './guard', '--session-check', '/bin/true',
  '--session-idle', 'forever'], {cwd, stdio: ['ignore', 'pipe', 'inherit']})
const ended = once(server, 'exit')
const deadline = setTimeout(() => server.kill('SIGKILL'), 16000)
let pid
try {
  const [line] = await Promise.race([once(server.stdout, 'data'), ended])
  assert.match(String(line), /http:\/\/127\.0\.0\.1:/)
  const base = String(line).match(/http:\/\/127\.0\.0\.1:\d+/)[0]
  // A property probe must not keep the server in the render device owner list.
  const fds = '/proc/'+server.pid+'/fd/'
  for (const fd of readdirSync(fds)) {
    try {
      assert(!readlinkSync(fds+fd).startsWith('/dev/dri/renderD'))
    } catch (e) {
      if (e.code !== 'ENOENT') throw e
    }
  }
  const post = (path, body, timeout) => fetch(base+'/v1/'+path, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), signal:AbortSignal.timeout(timeout)
  })
  const load = post('load', {mode:'speed'}, 15000).catch(()=>null)
  for (let i = 0; i < 250 && !existsSync(marker); i++) await delay(20)
  pid = Number(readFileSync(marker, 'utf8'))
  assert(Number.isSafeInteger(pid) && pid > 1)
  assert.equal(Number(readFileSync('/proc/'+pid+'/stat', 'utf8').split(' ')[4]), pid)
  assert.equal((await post('unload', {}, 1500)).status,409)
  assert.equal((await post('images', {prompt:'sky'}, 1500)).status,409)
  const start = Date.now()
  server.kill('SIGTERM')
  assert.deepEqual(await ended, [0, null])
  await load
  assert(Date.now() - start < 11000)
  assert(!existsSync('/proc/'+pid))
  pid = undefined
} finally {
  clearTimeout(deadline)
  if (server.exitCode === null && server.signalCode === null) server.kill('SIGKILL')
  if (pid > 1) {
    try { process.kill(-pid, 'SIGKILL') } catch {}
  }
  await ended
  rmSync(cwd, {recursive: true, force: true})
}

// SPDX-License-Identifier: Apache-2.0
import { mount } from './mount'
import type { ImageItem, ReferenceImage } from './desk'

export async function api(path: string, body?: unknown, signal?: AbortSignal) {
  const response = await fetch(mount + path, {
    signal,
    ...(body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }),
  })
  const fallback = 'Server request failed (HTTP ' + response.status + ').'
  let result
  try {
    result = await response.json()
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error(response.ok ? 'Expected JSON from the server.' : fallback)
  }
  if (!response.ok) throw new Error(typeof result?.error === 'string' && result.error || fallback)
  return result
}
export const gallery = (action: string, body?: unknown, signal?: AbortSignal) =>
  api('/v1/gallery' + (action ? '/' + action : ''), body, signal)

export async function pixels(url: string) {
  const response = await fetch(url)
  if (!response.ok) throw new Error('Image unavailable.')
  return response.blob()
}

// Earlier versions kept private uploads here. Never create a database, write
// to it, or transfer anything until the user explicitly chooses to import.
export async function legacyAvailable() {
  try {
    if (localStorage.getItem('imagen.imported')) return false
    if (indexedDB.databases && !(await indexedDB.databases()).some((db) => db.name === 'xe-imagen'))
      return false
    const db = await openLegacy()
    try {
      const tx = db.transaction(['images', 'references'], 'readonly')
      return await new Promise<boolean>((resolve, reject) => {
        const images = tx.objectStore('images').count()
        const uploads = tx.objectStore('references').count()
        tx.oncomplete = () => resolve(images.result + uploads.result > 0)
        tx.onabort = () => reject(tx.error)
      })
    } finally {
      db.close()
    }
  } catch {
    return false
  }
}
function openLegacy() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open('xe-imagen')
    req.onupgradeneeded = () => req.transaction?.abort()
    req.onerror = () => reject(req.error)
    req.onsuccess = () => resolve(req.result)
  })
}
export async function legacyData() {
  const db = await openLegacy()
  function read<T>(store: string, metadataOnly = false) {
    return new Promise<T[]>((resolve, reject) => {
      const tx = db.transaction(store, 'readonly')
      const req = tx.objectStore(store).openCursor()
      const rows: T[] = []
      req.onsuccess = () => {
        const c = req.result
        if (!c) return
        const data = c.value
        if (metadataOnly) delete data.blob
        rows.push(data)
        c.continue()
      }
      tx.oncomplete = () => resolve(rows)
      tx.onabort = () => reject(tx.error)
    })
  }
  try {
    return {
      references: await read<ReferenceImage & { blob: Blob }>('references'),
      images: await read<ImageItem>('images', true),
    }
  } finally {
    db.close()
  }
}

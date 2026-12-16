// SPDX-License-Identifier: Apache-2.0
// An embedded Studio uses the host's authenticated, same-origin API mount.
// Never accept a remote origin or prefix from a query parameter.
export const mount = location.pathname.startsWith('/api/studio/') ? '/api/studio' : ''
export const route = () => location.pathname.slice(mount.length) || '/'

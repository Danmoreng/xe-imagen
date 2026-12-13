// SPDX-License-Identifier: Apache-2.0
import type { Layout, Region } from './desk'

export type Additions = { scene: string; subject: string; target: string }
export type Link = { target: number; relationship: string; additions: Additions }
export type LinkRequest = {
  subject: number
  target: number
  relationship: string
  snapshot: string
}

export function canLink(layout: Layout, subject: number, target: number) {
  const seen = new Set([subject])
  let index: number | undefined = target
  while (index !== undefined) {
    if (seen.has(index) || layout.elements[index]?.type !== 'obj') return false
    seen.add(index)
    index = layout.elements[index].link?.target
  }
  return layout.elements[subject]?.type === 'obj'
}

// Each generated sentence owns one line. Keep any lines the author edited.
function withoutLine(value: string, addition: string) {
  const lines = value.split('\n')
  const index = lines.lastIndexOf(addition)
  if (index >= 0) lines.splice(index, 1)
  return lines.join('\n')
}
const append = (value: string, addition: string) => (value ? value + '\n' + addition : addition)

export function unlink(layout: Layout, index: number) {
  const subject = layout.elements[index]
  const link = subject.link
  if (!link) return
  const target = layout.elements[link.target]
  layout.high_level_description = withoutLine(layout.high_level_description, link.additions.scene)
  subject.desc = withoutLine(subject.desc, link.additions.subject)
  target.desc = withoutLine(target.desc, link.additions.target)
  delete subject.link
}

export function detachRegion(layout: Layout, index: number) {
  layout.elements.forEach((r, i) => {
    if (i === index || r.link?.target === index) unlink(layout, i)
  })
}

// Keep the identity of each target through moves, insertion and deletion.
export function reorderRegions(layout: Layout, action: () => void) {
  const previous = [...layout.elements]
  action()
  for (const r of layout.elements)
    if (r.link) r.link.target = layout.elements.indexOf(previous[r.link.target])
}

export function duplicateRegion(layout: Layout, index: number): Region {
  const copy: Layout = JSON.parse(JSON.stringify(layout))
  detachRegion(copy, index)
  return copy.elements[index]
}

export function linkInput(request: LinkRequest) {
  const layout: Layout = JSON.parse(request.snapshot)
  if (!canLink(layout, request.subject, request.target))
    throw new Error('Choose a different target object.')
  unlink(layout, request.subject)
  const subject = layout.elements[request.subject]
  const target = layout.elements[request.target]
  if (!subject.desc.trim() || !target.desc.trim())
    throw new Error('Describe both objects before linking them.')
  return {
    scene: layout.high_level_description,
    subject: subject.desc,
    target: target.desc,
    relationship: request.relationship,
    palette: subject.color_palette,
  }
}

export function applyLink(layout: Layout, request: LinkRequest, additions: Additions) {
  const subject = layout.elements[request.subject]
  const target = layout.elements[request.target]
  unlink(layout, request.subject)
  layout.high_level_description = append(layout.high_level_description, additions.scene)
  subject.desc = append(subject.desc, additions.subject)
  target.desc = append(target.desc, additions.target)
  subject.link = {
    target: request.target,
    relationship: request.relationship,
    additions: { ...additions },
  }
}

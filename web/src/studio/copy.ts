export const studioLabel = (label: string) => label
export function studioText(label: string, values: Record<string, string | number> = {}) {
  return label.replace(/\{(\w+)\}/g, (_, key) => String(values[key] ?? ''))
}

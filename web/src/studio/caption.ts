// SPDX-License-Identifier: Apache-2.0
export const isJson = (text: string) => /^\s*(\{|\x60{3})/.test(text)

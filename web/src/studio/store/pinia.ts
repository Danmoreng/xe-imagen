// SPDX-License-Identifier: Apache-2.0
import { createPinia } from 'pinia'

// The polling service and the Vue tree share one Studio instance per browser tab.
export const pinia = createPinia()

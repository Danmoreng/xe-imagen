import { pinia } from './studio/store/pinia'
import { createApp } from 'vue'
import './studio/bootstrap-scoped.css'
import './studio/desk.css'
import './studio.css'
import App from './App.vue'
createApp(App).use(pinia).mount('#app')

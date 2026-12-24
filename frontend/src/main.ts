import '@fontsource/b612/400.css'
import '@fontsource/b612/700.css'
import '@fontsource-variable/sofia-sans-extra-condensed'
import './app.css'
import { mount } from 'svelte'
import App from './App.svelte'

export default mount(App, { target: document.getElementById('app')! })

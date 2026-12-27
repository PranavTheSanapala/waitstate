import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

// Link previews need a full address, which only the host knows. Netlify passes it as URL.
const previewImage = (): Plugin => ({
  name: 'preview-image',
  transformIndexHtml: () => process.env.URL
    ? [{ tag: 'meta', attrs: { property: 'og:image', content: `${process.env.URL}/social.png` }, injectTo: 'head' }]
    : [],
})

// Relative base so the same build works at a domain root or under /waitstate/.
export default defineConfig({
  base: './',
  // The single-file build runs in sandboxed previews, where there is no server to count visitors.
  define: { __LIVE_COUNT__: JSON.stringify(!process.env.SINGLE_FILE) },
  plugins: [react(), tailwindcss(), previewImage(), ...(process.env.SINGLE_FILE ? [viteSingleFile()] : [])],
})

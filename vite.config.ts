import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

// Relative base so the same build works at a domain root or under /waitstate/.
export default defineConfig({
  base: './',
  // The single-file build runs in sandboxed previews, where there is no server to count visitors.
  define: { __LIVE_COUNT__: JSON.stringify(!process.env.SINGLE_FILE) },
  plugins: [react(), tailwindcss(), ...(process.env.SINGLE_FILE ? [viteSingleFile()] : [])],
})

import { copyFile, mkdir } from 'node:fs/promises'

const source = new URL('../node_modules/swagger-ui-dist/', import.meta.url)
const output = process.argv.includes('--dev') ? '.vercel-static' : 'dist'
const target = new URL(`../${output}/api-docs-assets/`, import.meta.url)
const assets = [
  'swagger-ui-bundle.js',
  'swagger-ui.css',
  'favicon-32x32.png',
  'LICENSE',
  'NOTICE',
  'swagger-ui-bundle.js.LICENSE.txt',
]

await mkdir(target, { recursive: true })
await Promise.all(assets.map(name => copyFile(new URL(name, source), new URL(name, target))))

// Browser check: drives the main flow and saves screenshots. Usage: node scripts/shoot.mjs [url] [outDir]
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright'

const url = process.argv[2] ?? 'http://127.0.0.1:8000'
const out = process.argv[3] ?? 'shots'
mkdirSync(out, { recursive: true })
const browser = await chromium.launch({ args: ['--use-gl=angle', '--enable-webgl', '--ignore-gpu-blocklist'] })
const problems = []
const check = (ok, what) => {
  console.log(ok ? 'ok  ' : 'FAIL', what)
  if (!ok) problems.push(what)
}

async function visit(name, viewport, extra = {}) {
  const page = await (await browser.newContext({ viewport, ...extra })).newPage()
  page.on('console', (m) => m.type() === 'error' && check(false, `${name} console: ${m.text()}`))
  page.on('pageerror', (e) => check(false, `${name} error: ${e.message}`))
  page.on('requestfailed', (r) => !r.failure()?.errorText.includes('ABORTED') && check(false, `${name} request failed: ${r.url()}`))
  await page.goto(url, { waitUntil: 'networkidle' })
  await page.waitForSelector('.map[data-ready=true]', { timeout: 20000 })
  await page.waitForTimeout(4200)
  await page.screenshot({ path: `${out}/${name}-0-hero.png` })
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
  check(!overflow, `${name}: no sideways scrolling`)
  check(await page.evaluate(() => document.fonts.check('600 40px DINish')), `${name}: font loaded`)
  for (const [i, sel] of ['.work', '.nearest', '.signals', '.trips', '.confidence', '.limits', '.own'].entries()) {
    await page.locator(sel).evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }))
    await page.waitForTimeout(sel === '.work' ? 1300 : 300)
    await page.screenshot({ path: `${out}/${name}-${i + 1}-${sel.slice(1)}.png` })
  }
  for (let i = 0; i < 4; i++) {
    await page.locator('.steps li').nth(i).evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }))
    await page.waitForTimeout(450)
    check(await page.locator('.steps li').nth(i).evaluate((el) => el.classList.contains('on')), `${name}: step ${i + 1} shows`)
    await page.screenshot({ path: `${out}/${name}-steps-${i + 1}.png` })
  }
  return page
}

const [page] = await Promise.all([
  visit('desktop', { width: 1440, height: 900 }),
  visit('phone', { width: 390, height: 844 }, { hasTouch: true, isMobile: true, deviceScaleFactor: 2, reducedMotion: 'reduce' }),
])

// Main flow on desktop: pick a trip, play it, inspect a point, change layers, upload.
await page.locator('.work').evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }))
const facts = () => page.locator('.facts').innerText()
const before = await facts()
await page.getByRole('button', { name: /Bourges/ }).click()
await page.waitForFunction((t) => document.querySelector('.facts')?.innerText !== t, before)
check(true, 'picking a trip shows its results')
await page.getByRole('button', { name: 'Play trip' }).click()
await page.waitForTimeout(1500)
await page.getByRole('button', { name: 'Pause' }).click()
check(Number(await page.locator('.player input').inputValue()) > 5, 'playback moves the vehicle')
await page.getByRole('button', { name: 'Show vehicle' }).click()
await page.waitForTimeout(1300)
await page.getByLabel('Color by confidence').check()
const box = await page.locator('.map').boundingBox()
scan: for (let dy = 0; dy < 60; dy += 8)
  for (const [x, y] of [[dy, 0], [-dy, 0], [0, dy], [0, -dy], [dy, dy], [-dy, dy], [dy, -dy], [-dy, -dy]]) {
    await page.mouse.click(box.x + box.width / 2 + x, box.y + box.height / 2 + y)
    if (await page.locator('.inspect').count()) break scan
  }
check((await page.locator('.inspect tbody tr').count()) > 0, 'clicking a GPS point lists its candidate roads')
await page.waitForTimeout(400)
await page.screenshot({ path: `${out}/desktop-inspect.png` })
const [file] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download GeoJSON' }).click()])
check(file.suggestedFilename().endsWith('.geojson'), 'route downloads as GeoJSON')

const demo = new URL('../../data/demo/00000009/', import.meta.url).pathname
await page.locator('.upload input').setInputFiles(['track', 'nodes', 'arcs'].map((e) => `${demo}00000009.${e}`))
await page.getByRole('button', { name: 'Match my trip' }).click()
await page.waitForFunction(() => !document.querySelector('.facts .main'))
check(true, 'uploading three files matches a new trip')
await page.locator('.upload input').setInputFiles([{ name: 'bad.track', mimeType: 'text/plain', buffer: Buffer.from('hello') }])
page.removeAllListeners('console')
await page.getByRole('button', { name: 'Match my trip' }).click()
await page.waitForSelector('.error')
check(/track/.test(await page.locator('.error').innerText()), 'a bad file is explained')
await browser.close()
if (problems.length) process.exit(1)

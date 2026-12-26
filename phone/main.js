// SPDX-License-Identifier: GPL-3.0-or-later
import { h, fill, icon, phone, keep, go, home, back, screen, button, card, head, row, field, input, stepper, picker, progress } from './kit/kit.js'

let versions = ['latest'], shot = null
const want = { version: 'latest', center: '', distance: 0, fov: 0, low: -64, high: 320, ...keep.get('want', {}) }
const set = k => v => { want[k] = v; keep.set('want', want) }
const main = h('div.gap')

async function pick() { const [f] = await phone.pick(['image/*']); if (f) await use(f.path) }
async function use(path) { shot = await phone.call('picture', { path }); back(); show() }

function show() {
  if (!shot) return fill(main, h('div.card.pad.gap', h('div.title', 'Where was this screenshot taken?'),
    h('div', 'Pick a Minecraft screenshot. ScreenshotFinder reads how the grass, stone and flowers are turned, and works out the coordinates.'),
    button('Pick a screenshot', pick, { kind: 'wide', icon: 'image' })),
  h('div.dim.side', 'It works best with grass or stone ground close to the camera and no shaders. The screenshot stays on your phone.'))
  fill(main, h('div.shot', h('img', { src: '/~/screenshot?' + shot.at, alt: 'Your screenshot' }), button('Change', pick, { kind: 'tonal', icon: 'image' })),
    h('div.card.pad.gap',
      field('Minecraft version', picker('Minecraft version', versions, want.version, set('version'), { own: true, label: v => v === 'latest' ? 'Newest' : v })),
      button('Find the place', find, { kind: 'wide', icon: 'search' })),
    card(row({ icon: 'tune', name: 'Search options', about: about(), onclick: options })))
}

function about() {
  const say = []
  if (want.center.trim() || want.distance) say.push(`${want.distance || 2000} blocks around ${want.center.trim() || '0, 0'}`)
  if (want.low !== -64 || want.high !== 320) say.push(`height ${want.low} to ${want.high}`)
  if (want.fov) say.push(`field of view ${want.fov}`)
  return say.join(', ') || 'Everything automatic'
}

function options() {
  go(screen({ title: 'Search options', left: show },
    h('div.card.pad.gap',
      field('Search around x, z', input(want.center, set('center'), { placeholder: '0, 0' })),
      h('div.dim', 'Set this when you know roughly where it was. You can also type the X Y Z from F3.'),
      field('Search distance in blocks', stepper(want.distance, set('distance'), { min: 0, max: 30000000, step: 1000, none: 'Automatic' })),
      h('div.dim', 'Automatic searches 2000 blocks around, or the whole world when enough flowers are in the picture.')),
    h('div.card.pad.gap',
      field('Lowest height', stepper(want.low, set('low'), { min: -64, max: 320, step: 16 })),
      field('Highest height', stepper(want.high, set('high'), { min: -64, max: 320, step: 16 })),
      field('Field of view', stepper(want.fov, set('fov'), { min: 0, max: 110, step: 5, none: 'Find it' })))))
}

async function find() {
  const what = h('div', 'Starting…')
  const off = phone.on('progress', w => { what.textContent = w })
  phone.awake(true)
  fill(main, h('div.shot', h('img', { src: '/~/screenshot?' + shot.at, alt: 'Your screenshot' })),
    h('div.card.pad.gap', h('div.title', 'Looking for the place'), what, progress(null),
      h('div.dim', 'This takes a few minutes on a phone. You can use other apps meanwhile.'),
      button('Stop', e => { what.textContent = 'Stopping…'; return phone.call('stop') }, { kind: 'tonal wide' })))
  try {
    const { version, center, distance, fov, low, high } = want
    const r = await phone.call('find', { version, center, distance, fov, low, high })
    show()
    if (r) result(r)
  } catch (e) { show(); throw e } finally { off(); phone.awake(false) }
}

const from = p => p.screen ? 'Read from the text on the screenshot, not checked against the blocks'
  : `${p.blocks} blocks${p.plants ? ` and ${p.plants} plants` : ''} fit${p.misses ? `, ${p.misses} don’t` : ''}`
const seenMap = tag => tag && h('div.card.pad.gap', h('div.title', 'The blocks it read, from above'), h('img.map', { src: `/~/map?of=${encodeURIComponent(tag)}&t=${Date.now()}`, alt: 'Map of the blocks' }), h('div.dim', 'North is up.'))

function result(r) {
  const [best, ...others] = r.places
  const more = h('div.gap'), notes = h('div.card.pad.gap.notes', r.notes.map(n => h('div.dim', n)))
  go(screen({ title: best ? 'Found it' : 'No place found' },
    best ? h('div.card.pad.gap.soft', h('div.where', h('b', best.x), h('b', best.y), h('b', best.z)), h('div.axes', h('span', 'X'), h('span', 'Y'), h('span', 'Z')),
      h('div', from(best) + '.'),
      button('Copy the /tp command', () => phone.copy(best.tp, 'Copied. Paste it into Minecraft’s chat.'), { kind: 'wide', icon: 'content_copy' }), button('Share', () => phone.share({ text: `${best.x} ${best.y} ${best.z}\n${best.tp}` }), { kind: 'tonal wide', icon: 'share' }))
      : h('div.card.pad.gap', h('div.title', 'Things to try'),
        h('div', 'Pick the Minecraft version the screenshot is from.'),
        h('div', 'In the search options, type where you think it was, or a larger distance.'),
        h('div', 'Use a screenshot with more flat grass or stone close to the camera.')),
    others.length > 0 && [head('Other places that fit'), card(others.map(p => row({ icon: 'location_on', name: `${p.x} ${p.y} ${p.z}`, about: from(p), end: icon('content_copy'), onclick: () => phone.copy(p.tp) })))],
    seenMap(best ? best.map : r.map),
    more, r.notes.length > 0 && fill(more, card(row({ icon: 'info', name: 'What it did', onclick: () => more.replaceWith(notes) })))))
}

phone.on('shared', x => x.files && use(x.files[0].path))
home(screen({ title: 'ScreenshotFinder', big: true }, main))
show()
export const started = phone.call('versions').then(v => { versions = v; show() })

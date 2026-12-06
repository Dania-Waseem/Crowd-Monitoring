// API client. VITE_API_URL = base URL of the inference API (Hugging Face Space). VITE_MOCK=1 fakes it for UI work.
export const API = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
export const MOCK = import.meta.env.VITE_MOCK === '1' || !API

export const NO_DAMAGE = { noise: 0, blur: 0, dark: 1 }
export const isDamaged = (d) => d.noise > 0 || d.blur >= 3 || d.dark < 0.999

async function errorText(r) {
  try { const j = await r.json(); return j.detail || r.statusText } catch { return r.statusText }
}

export async function health() {
  if (MOCK) return { ok: true, mock: true }
  const r = await fetch(`${API}/health`)
  if (!r.ok) throw new Error(await errorText(r))
  return r.json()
}

export async function predict(file, damage = NO_DAMAGE, signal) {
  if (MOCK) return mockPredict(file, damage, signal)
  const fd = new FormData()
  fd.append('image', file)
  fd.append('noise', damage.noise)
  fd.append('blur', damage.blur)
  fd.append('dark', damage.dark)
  const r = await fetch(`${API}/predict`, { method: 'POST', body: fd, signal })
  if (!r.ok) throw new Error(await errorText(r))
  return r.json()
}

// Streams one JSON object per line: {type:'info'} then {type:'sample', t, baseline, improved} ... {type:'done'}
export async function videoStream(file, every, maxSamples, onEvent, signal) {
  if (MOCK) return mockVideo(every, maxSamples, onEvent, signal)
  const fd = new FormData()
  fd.append('video', file)
  fd.append('every', every)
  fd.append('max_samples', maxSamples)
  const r = await fetch(`${API}/video`, { method: 'POST', body: fd, signal })
  if (!r.ok) throw new Error(await errorText(r))
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim()
      buf = buf.slice(i + 1)
      if (line) onEvent(JSON.parse(line))
    }
  }
}

// ---------------------------------------------------------------- mock (development only) -----------------
const sleep = (ms, signal) => new Promise((res, rej) => {
  const t = setTimeout(res, ms)
  signal?.addEventListener('abort', () => { clearTimeout(t); rej(new DOMException('aborted', 'AbortError')) })
})

function blobUrl(file) { return new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(file) }) }

function makeMockHeat(w, h, blobs, strength) {
  const c = document.createElement('canvas')
  c.width = 200
  c.height = Math.max(80, Math.round((200 * h) / Math.max(1, w)))
  const ctx = c.getContext('2d')
  for (const [bx, by, r, a] of blobs) {
    const x = bx * c.width
    const y = by * c.height
    const rad = r * c.width
    const g = ctx.createRadialGradient(x, y, 1, x, y, rad)
    const alpha = Math.min(0.95, a * strength)
    g.addColorStop(0, `rgba(220, 30, 0, ${alpha})`)
    g.addColorStop(0.42, `rgba(255, 195, 0, ${alpha * 0.65})`)
    g.addColorStop(0.75, `rgba(0, 180, 255, ${alpha * 0.3})`)
    g.addColorStop(1, 'rgba(0, 40, 180, 0)')
    ctx.fillStyle = g
    ctx.fillRect(0, 0, c.width, c.height)
  }
  return c.toDataURL()
}

async function mockPredict(file, d, signal) {
  await sleep(350, signal)
  const url = await blobUrl(file)
  const img = await new Promise((res) => { const i = new Image(); i.onload = () => res(i); i.src = url })
  const c = document.createElement('canvas')
  c.width = img.width; c.height = img.height
  const ctx = c.getContext('2d')
  ctx.filter = `brightness(${d.dark}) blur(${d.blur / 4}px)`
  ctx.drawImage(img, 0, 0)
  const loss = 1 - Math.min(0.88, d.noise / 62 + d.blur / 42 + (1 - d.dark) * 0.5)
  const name = (file?.name || '').toLowerCase()
  const ref = name.includes('ucf') ? 1998 : name.includes('sha') ? 579 : name.includes('brt') ? 6 : 165
  const baseRatio = name.includes('ucf') ? 0.15 : name.includes('sha') ? 0.44 : name.includes('brt') ? 0.94 : 0.75
  const impRatio = name.includes('ucf') ? 0.84 : name.includes('sha') ? 0.92 : name.includes('brt') ? 1.05 : 0.95
  const baseBlobs = [[0.34, 0.56, 0.24, 0.72], [0.62, 0.5, 0.2, 0.6]]
  const impBlobs = [
    [0.24, 0.34, 0.2, 0.82], [0.5, 0.36, 0.24, 0.9], [0.76, 0.38, 0.2, 0.8],
    [0.32, 0.62, 0.24, 0.88], [0.64, 0.6, 0.24, 0.86],
  ]
  return {
    width: img.width, height: img.height, resized: false, seconds: 0.35, image: c.toDataURL('image/jpeg', 0.88),
    baseline: { count: ref * baseRatio * loss * loss, heatmap: makeMockHeat(img.width, img.height, baseBlobs, Math.max(0.2, loss)) },
    improved: { count: ref * impRatio * (0.78 + 0.22 * loss), heatmap: makeMockHeat(img.width, img.height, impBlobs, 0.78 + 0.22 * loss) },
  }
}

async function mockVideo(every, maxSamples, onEvent, signal) {
  onEvent({ type: 'info', fps: 25, duration: every * maxSamples })
  for (let k = 0; k < maxSamples; k++) {
    await sleep(250, signal)
    const w = 60 + 40 * Math.sin(k / 3) + (k > 14 ? 50 : 0)
    onEvent({ type: 'sample', t: k * every, baseline: w * 0.5, improved: w })
  }
  onEvent({ type: 'done' })
}

import { useState } from 'react'

const KINDS = ['track', 'nodes', 'arcs'] as const
type Kind = (typeof KINDS)[number]
const HELP: Record<Kind, string> = {
  track: 'longitude, latitude, seconds',
  nodes: 'longitude, latitude',
  arcs: 'from node, to node',
}

export default function Upload({ busy, onFiles }: { busy: boolean; onFiles: (f: Record<Kind, File>) => Promise<boolean> }) {
  const [files, setFiles] = useState<Partial<Record<Kind, File>>>({})
  const [note, setNote] = useState('')

  const add = (list: FileList | null) => {
    if (!list?.length) return
    const next = { ...files }
    const unknown: string[] = []
    for (const f of list) {
      const kind = KINDS.find((k) => f.name.toLowerCase().endsWith(`.${k}`))
      if (kind) next[kind] = f
      else unknown.push(f.name)
    }
    setFiles(next)
    setNote(unknown.length ? `Skipped ${unknown.join(', ')}. File names must end in .track, .nodes or .arcs.` : '')
  }

  const missing = KINDS.filter((k) => !files[k])
  return (
    <form
      className="upload"
      onSubmit={(e) => {
        e.preventDefault()
        if (!missing.length) void onFiles(files as Record<Kind, File>)
      }}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault()
        add(e.dataTransfer.files)
      }}
    >
      <h3>Your own trip</h3>
      <ul>
        {KINDS.map((k) => (
          <li key={k} className={files[k] ? 'ok' : ''}>
            <b>.{k}</b> {files[k]?.name ?? HELP[k]}
          </li>
        ))}
      </ul>
      <label className="pick">
        Choose three files
        <input type="file" multiple accept=".track,.nodes,.arcs" onChange={(e) => add(e.target.files)} />
      </label>
      <button type="submit" disabled={busy || missing.length > 0}>
        Match my trip
      </button>
      <p className="note" aria-live="polite">
        {note || (missing.length && missing.length < 3 ? `Still needed: ${missing.map((k) => `.${k}`).join(' and ')}` : '')}
      </p>
    </form>
  )
}

import { useEffect, useState } from 'react'

// Sends one message to our own server, which runs the agent. The server streams
// back one JSON event per line, and we pass each one to onEvent as it arrives.
// history is the conversation so far, so the agent can remember it.
async function askAgent(message, history, employee, onEvent) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, history, employee }),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.error ?? 'The server did not answer. Is it running?')
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = '' // the start of a line whose end hasn't arrived yet
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += value
    const lines = buffer.split('\n')
    buffer = lines.pop()
    for (const line of lines) {
      if (line) onEvent(JSON.parse(line))
    }
  }
}

// The chunks are Markdown. Hide the marks that only make sense to a program.
function plainText(markdown) {
  return markdown
    .replaceAll('**', '')
    .replace(/^\|[ |-]+\|\n/gm, '') // the line under a table's header
    .replace(/^\| ?| ?\|$/gm, '')
}

// Shows an answer. Each [2] in the text becomes a button that opens source 2.
function Answer({ text, sources }) {
  const [open, setOpen] = useState(null)
  const source = sources[open]

  function show(part) {
    const match = part.match(/^\[([\d, ]+)\]$/)
    if (!match) return part
    return match[1].split(',').map((piece) => {
      const number = Number(piece)
      if (!sources[number]) return null // the model made this number up
      return (
        <button
          key={number}
          className="cite"
          aria-label={`Source ${number}: ${sources[number].title}`}
          aria-expanded={open === number}
          onClick={() => setOpen(open === number ? null : number)}
        >
          {number}
        </button>
      )
    })
  }

  return (
    <div className="message agent">
      {text.split(/(\[\d+(?:, *\d+)*\])/).map((part, index) => (
        <span key={index}>{show(part)}</span>
      ))}
      {source && (
        <aside className="source">
          <strong>{source.title}</strong>
          <small>
            {source.heading} · {source.code}, version {source.version}
            {source.page && `, page ${source.page}`}
          </small>
          <p>{plainText(source.text)}</p>
        </aside>
      )}
    </div>
  )
}

const TOOL_LABELS = {
  search_documents: (args) => `Searching: ${args.question}`,
  get_my_details: () => 'Looking up your grade and site',
}

export default function App() {
  const [employees, setEmployees] = useState([])
  const [employee, setEmployee] = useState('sana') // who is asking
  const [messages, setMessages] = useState([]) // what the page shows
  const [draft, setDraft] = useState('') // what is typed in the box
  const [waiting, setWaiting] = useState(false)

  useEffect(() => {
    fetch('/api/employees')
      .then((response) => response.json())
      .then(setEmployees)
      .catch(() => addMessage('error', 'The server did not answer. Is it running?'))
  }, [])

  function addMessage(role, text) {
    setMessages((current) => [...current, { role, text }])
  }

  // A piece of the answer: add it to the agent's last message, or start a new one.
  function addText(text, sources) {
    setMessages((current) => {
      const last = current.at(-1)
      if (last?.role !== 'agent') return [...current, { role: 'agent', text, sources }]
      return [...current.slice(0, -1), { ...last, text: last.text + text }]
    })
  }

  async function handleSubmit(event) {
    event.preventDefault()
    const message = draft.trim()
    if (!message || waiting) return

    // Only what was said goes in the history: not tool lines or errors.
    const history = messages
      .filter((m) => m.role === 'user' || m.role === 'agent')
      .map(({ role, text }) => ({ role, text }))

    const sources = {} // the sources of this answer, by number
    function handleEvent(event) {
      if (event.type === 'token') addText(event.text, sources)
      if (event.type === 'source') sources[event.number] = event
      if (event.type === 'tool_start') {
        addMessage('tool', TOOL_LABELS[event.name]?.(event.args) ?? `Using ${event.name}`)
      }
      if (event.type === 'error') addMessage('error', event.error)
    }

    addMessage('user', message)
    setDraft('')
    setWaiting(true)
    try {
      await askAgent(message, history, employee, handleEvent)
    } catch (error) {
      addMessage('error', error.message)
    } finally {
      setWaiting(false)
    }
  }

  // Another person starts a new conversation: they mustn't see the old answers.
  function handleEmployee(event) {
    setEmployee(event.target.value)
    setMessages([])
  }

  const writing = messages.at(-1)?.role === 'agent'

  return (
    <main>
      <header>
        <h1>HR assistant</h1>
        <label>
          You are{' '}
          <select value={employee} onChange={handleEmployee} disabled={waiting}>
            {employees.map((person) => (
              <option key={person.id} value={person.id}>
                {person.name}, {person.job} ({person.grade}, {person.site})
              </option>
            ))}
          </select>
        </label>
      </header>

      <div className="messages" aria-live="polite">
        {messages.length === 0 && (
          <p className="hint">Ask about leave, pay, insurance, travel or anything else at work.</p>
        )}
        {messages.map((message, index) =>
          message.role === 'agent' ? (
            <Answer key={index} text={message.text} sources={message.sources} />
          ) : (
            <p key={index} className={`message ${message.role}`}>
              {message.text}
            </p>
          ),
        )}
        {waiting && !writing && <p className="hint">Working on it…</p>}
      </div>

      <form onSubmit={handleSubmit}>
        <input
          aria-label="Your question"
          placeholder="Ask a question"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          autoFocus
        />
        <button disabled={waiting}>Send</button>
      </form>
    </main>
  )
}

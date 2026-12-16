import { useEffect, useRef, useState } from 'react'
import { getHistory, sendMessage } from './api.js'

// localStorage survives page reloads and browser restarts, so a customer who refreshes the
// page keeps the same conversation (the server keeps the session for 30 min of inactivity).
const SESSION_KEY = 'mockshop.chatSessionId'
// While a refund waits for staff (or a human owns the chat), ask the server for news this often.
const POLL_MS = 3000

const BANNERS = {
  waiting_approval: 'Your refund request is with our team for review. The decision will appear here.',
  with_human: 'A member of our team has your conversation and will reply soon.',
}

export default function ChatWidget() {
  const [open, setOpen] = useState(false)
  // The server creates the session id on the first message; we only remember it.
  const [sessionId, setSessionId] = useState(() => localStorage.getItem(SESSION_KEY))
  const [messages, setMessages] = useState([]) // [{role: 'customer' | 'bot', text}]
  const [status, setStatus] = useState('ok') // ok | waiting_approval | with_human
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState(null)
  // A ref (not state) because the polling timer must read the CURRENT value without
  // restarting the effect; changing a ref doesn't redraw the screen.
  const sendingRef = useRef(false)
  const endRef = useRef(null)

  // Load the conversation from the server whenever we know a session id (page load/reload).
  // The server is the source of truth: the transcript lives in Postgres, not in the browser.
  useEffect(() => {
    if (!sessionId) return
    let cancelled = false // ignore the answer if the component went away meanwhile
    getHistory(sessionId)
      .then((h) => {
        if (cancelled) return
        setMessages(h.messages)
        setStatus(h.status)
      })
      .catch((err) => {
        if (cancelled) return
        if (err.status === 404) {
          // Session expired in Redis: start fresh. The next message gets a new session.
          localStorage.removeItem(SESSION_KEY)
          setSessionId(null)
          setMessages([])
          setStatus('ok')
        } else {
          setError(err.message)
        }
      })
    return () => {
      cancelled = true
    }
  }, [sessionId])

  // Polling: only while the conversation is waiting for staff. When an admin approves the
  // refund, the backend resumes the graph and saves the bot's answer; the next poll shows it.
  // (Simpler than WebSockets, and a few requests per minute cost nothing.)
  useEffect(() => {
    if (!sessionId || status === 'ok') return
    let cancelled = false
    const timer = setInterval(async () => {
      if (sendingRef.current) return // don't overwrite the list while a message is in flight
      try {
        const h = await getHistory(sessionId)
        if (cancelled) return
        setMessages(h.messages)
        setStatus(h.status) // back to 'ok' -> this effect re-runs and stops polling
      } catch {
        // A missed poll is harmless; the next one tries again.
      }
    }, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(timer) // cleanup: without this, timers pile up on every status change
    }
  }, [sessionId, status])

  // Keep the newest message in view.
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sending, open])

  async function handleSend(e) {
    e.preventDefault() // a <form> submit would otherwise reload the page
    const text = input.trim()
    if (!text || sending) return

    // Show the customer's message at once ("optimistic update"); the bot's reply follows.
    setMessages((m) => [...m, { role: 'customer', text }])
    setInput('')
    setError(null)
    setSending(true)
    sendingRef.current = true
    try {
      const res = await sendMessage(sessionId, text)
      if (res.session_id !== sessionId) {
        localStorage.setItem(SESSION_KEY, res.session_id)
        setSessionId(res.session_id)
      }
      setMessages((m) => [...m, ...res.replies.map((t) => ({ role: 'bot', text: t }))])
      setStatus(res.status)
    } catch (err) {
      // The message was NOT processed (429 rate limit, 409 busy, 503 down): take it back out
      // and put the text back in the box so the customer can resend it.
      setMessages((m) => m.slice(0, -1))
      setInput(text)
      setError(err.message)
    } finally {
      setSending(false)
      sendingRef.current = false
    }
  }

  // While a refund waits, the server doesn't pass new messages to the bot anyway, so we
  // disable the box instead of letting the customer type into the void.
  const inputDisabled = sending || status === 'waiting_approval'

  return (
    <>
      {open && (
        <section className="chat-panel" aria-label="Support chat">
          <header className="chat-header">
            <span>Support</span>
            <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Close chat">
              ×
            </button>
          </header>

          {BANNERS[status] && <div className={`chat-banner ${status}`}>{BANNERS[status]}</div>}

          <div className="chat-messages">
            {messages.length === 0 && (
              <p className="chat-empty">Hi! Ask me about an order or a refund.</p>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`bubble ${m.role}`}>
                {m.text}
              </div>
            ))}
            {sending && (
              <div className="bubble bot typing" aria-label="Bot is typing">
                <span />
                <span />
                <span />
              </div>
            )}
            {error && <div className="chat-error">{error}</div>}
            <div ref={endRef} />
          </div>

          <form className="chat-input" onSubmit={handleSend}>
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={status === 'waiting_approval' ? 'Waiting for review…' : 'Type a message…'}
              maxLength={2000} // same limit as the API's ChatRequest
              disabled={inputDisabled}
              autoFocus
            />
            <button type="submit" disabled={inputDisabled || !input.trim()}>
              Send
            </button>
          </form>
        </section>
      )}

      <button className="chat-bubble" onClick={() => setOpen((o) => !o)} aria-label="Open support chat">
        {open ? '×' : '💬'}
      </button>
    </>
  )
}

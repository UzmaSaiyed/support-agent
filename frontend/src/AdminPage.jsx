import { useCallback, useEffect, useState } from 'react'
import { closeHandoff, decideRefund, listApprovals, listHandoffs } from './api.js'

// sessionStorage (not localStorage): the key is forgotten when the tab closes, so it doesn't
// sit on a shared computer forever. It is typed in by staff and never part of the build.
const KEY_STORAGE = 'mockshop.adminKey'
const REFRESH_MS = 10000

const formatDate = (iso) => (iso ? new Date(iso).toLocaleString() : '')

export default function AdminPage() {
  const [adminKey, setAdminKey] = useState(() => sessionStorage.getItem(KEY_STORAGE) || '')
  const [keyInput, setKeyInput] = useState('')
  const [refunds, setRefunds] = useState([])
  const [tickets, setTickets] = useState([])
  const [notes, setNotes] = useState({}) // {"refund-3": "...", "ticket-2": "..."}
  const [busy, setBusy] = useState(null) // which item a button is working on
  const [error, setError] = useState(null)
  const [notice, setNotice] = useState(null) // result of the last action
  const [lastLoaded, setLastLoaded] = useState(null)

  const logout = useCallback(() => {
    sessionStorage.removeItem(KEY_STORAGE)
    setAdminKey('')
    setRefunds([])
    setTickets([])
  }, [])

  // useCallback gives the same function between renders (until adminKey changes), so the
  // effect below doesn't restart its timer on every render.
  const load = useCallback(async () => {
    if (!adminKey) return
    try {
      // Both lists at the same time instead of one after the other.
      const [r, t] = await Promise.all([listApprovals(adminKey), listHandoffs(adminKey)])
      setRefunds(r)
      setTickets(t)
      setError(null)
      setLastLoaded(new Date())
    } catch (err) {
      if (err.status === 401) {
        logout()
        setError('Wrong admin key.')
      } else {
        setError(err.message)
      }
    }
  }, [adminKey, logout])

  // Load now, then every 10 s, so new refunds/tickets show up without clicking.
  useEffect(() => {
    if (!adminKey) return
    // The linter can't see that load() only sets state AFTER `await fetch` (async), which is
    // the normal "sync with an external system" use of an effect, not a cascading render.
    // oxlint-disable-next-line react/set-state-in-effect
    load()
    const timer = setInterval(load, REFRESH_MS)
    return () => clearInterval(timer)
  }, [adminKey, load])

  function handleLogin(e) {
    e.preventDefault()
    const key = keyInput.trim()
    if (!key) return
    sessionStorage.setItem(KEY_STORAGE, key)
    setAdminKey(key)
    setKeyInput('')
    setError(null)
  }

  // Shared by all buttons: run the action, show its message, reload the lists.
  async function act(id, action) {
    setBusy(id)
    setNotice(null)
    setError(null)
    try {
      const res = await action()
      setNotice(res.message)
      setNotes((n) => ({ ...n, [id]: '' }))
      await load()
    } catch (err) {
      // 409 = someone else already decided: reload so the stale row disappears.
      setError(err.message)
      if (err.status === 409 || err.status === 404) await load()
    } finally {
      setBusy(null)
    }
  }

  if (!adminKey) {
    return (
      <div className="page">
        <AdminTopbar />
        <main className="admin">
          <form className="card login" onSubmit={handleLogin}>
            <h2>Staff sign-in</h2>
            <p className="muted">Paste the ADMIN_API_KEY from the server's .env.</p>
            <input
              type="password"
              value={keyInput}
              onChange={(e) => setKeyInput(e.target.value)}
              placeholder="Admin key"
              autoFocus
            />
            <button type="submit">Open inbox</button>
            {error && <p className="error">{error}</p>}
          </form>
        </main>
      </div>
    )
  }

  const noteInput = (id, placeholder) => (
    <input
      className="note"
      value={notes[id] || ''}
      onChange={(e) => setNotes((n) => ({ ...n, [id]: e.target.value }))}
      placeholder={placeholder}
      maxLength={500} // same limit as the API
    />
  )

  return (
    <div className="page">
      <AdminTopbar>
        <span className="muted small">{lastLoaded && `Updated ${lastLoaded.toLocaleTimeString()}`}</span>
        <button className="secondary" onClick={load}>Refresh</button>
        <button className="secondary" onClick={logout}>Sign out</button>
      </AdminTopbar>

      <main className="admin">
        {error && <p className="error">{error}</p>}
        {notice && <p className="notice">{notice}</p>}

        <section>
          <h2>Pending refunds ({refunds.length})</h2>
          {refunds.length === 0 ? (
            <p className="muted">Nothing waiting for approval.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Order</th>
                  <th>Amount</th>
                  <th>Reason</th>
                  <th>Requested</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {refunds.map((r) => {
                  const id = `refund-${r.refund_id}`
                  return (
                    <tr key={r.refund_id}>
                      <td>{r.refund_id}</td>
                      <td>{r.order_id}</td>
                      {/* Money comes from the API as a string ("2499.00"): shown as-is, never parsed
                          into a JS float, so no rounding surprises. */}
                      <td className="amount">₹{r.amount}</td>
                      <td>{r.reason}</td>
                      <td>{formatDate(r.created_at)}</td>
                      <td className="actions">
                        {noteInput(id, 'Note (optional)')}
                        <button
                          disabled={busy === id}
                          onClick={() => act(id, () => decideRefund(adminKey, r.refund_id, true, notes[id]))}
                        >
                          Approve
                        </button>
                        <button
                          className="danger"
                          disabled={busy === id}
                          onClick={() => act(id, () => decideRefund(adminKey, r.refund_id, false, notes[id]))}
                        >
                          Reject
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </section>

        <section>
          <h2>Open handoff tickets ({tickets.length})</h2>
          {tickets.length === 0 && <p className="muted">No customers waiting for a human.</p>}
          <div className="tickets">
            {tickets.map((t) => {
              const id = `ticket-${t.ticket_id}`
              return (
                <article key={t.ticket_id} className="card ticket">
                  <header>
                    <strong>Ticket #{t.ticket_id}</strong>
                    <span className={`tag ${t.reason}`}>{t.reason}</span>
                  </header>
                  <p className="muted small">
                    {t.customer_email || 'email unknown'} · opened {formatDate(t.created_at)}
                  </p>
                  {/* The summary was written for staff by the handoff node (LLM + code facts). */}
                  <pre className="summary">{t.summary}</pre>
                  <div className="actions">
                    {noteInput(id, 'Closing note (optional)')}
                    <button
                      disabled={busy === id}
                      onClick={() => act(id, () => closeHandoff(adminKey, t.ticket_id, notes[id]))}
                    >
                      Close &amp; hand back to bot
                    </button>
                  </div>
                </article>
              )
            })}
          </div>
        </section>
      </main>
    </div>
  )
}

function AdminTopbar({ children }) {
  return (
    <header className="topbar">
      <span className="brand">MockShop · Staff inbox</span>
      <div className="topbar-right">
        {children}
        <a href="#/" className="muted-link">Store</a>
      </div>
    </header>
  )
}

// All calls to the FastAPI backend live here, so components never build URLs or parse
// errors themselves. If the API changes, this is the only file to update.

// Vite replaces import.meta.env.VITE_* at BUILD time: the value ends up inside the public
// JavaScript bundle. So only public things (like the API URL) may go in VITE_ variables,
// never the admin key.
const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

// A failed request, with the HTTP status so the UI can react (401 = wrong key, 404 = expired).
export class ApiError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

async function request(path, { method = 'GET', body, adminKey } = {}) {
  const headers = {}
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  if (adminKey) headers['X-Admin-Key'] = adminKey

  let resp
  try {
    resp = await fetch(API_URL + path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    // fetch only throws when there is NO response: server down, or the browser blocked it (CORS).
    throw new ApiError(0, "Can't reach the server. Is the API running?")
  }

  const data = await resp.json().catch(() => null)
  if (!resp.ok) {
    // FastAPI puts the reason in "detail": a string for our HTTPExceptions, a list for 422s.
    const detail = data?.detail
    const message = typeof detail === 'string' ? detail : `Request failed (${resp.status})`
    throw new ApiError(resp.status, message)
  }
  return data
}

// --- customer ---
export const sendMessage = (sessionId, message) =>
  request('/chat', { method: 'POST', body: { session_id: sessionId, message } })

export const getHistory = (sessionId) => request(`/chat/${encodeURIComponent(sessionId)}`)

// --- staff (every call needs the admin key) ---
export const listApprovals = (adminKey) => request('/approvals', { adminKey })

export const decideRefund = (adminKey, refundId, approve, note) =>
  request(`/approvals/${refundId}`, { method: 'POST', adminKey, body: { approve, note: note || null } })

export const listHandoffs = (adminKey) => request('/handoffs', { adminKey })

export const closeHandoff = (adminKey, ticketId, note) =>
  request(`/handoffs/${ticketId}/close`, { method: 'POST', adminKey, body: { note: note || null } })

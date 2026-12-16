import ChatWidget from './ChatWidget.jsx'

// A plain mock store page. It's only here so the chat widget sits on a realistic page.
export default function StorePage() {
  return (
    <div className="page">
      <header className="topbar">
        <span className="brand">MockShop</span>
        <a href="#/admin" className="muted-link">Staff inbox</a>
      </header>
      <main className="store">
        <h1>Everything you need, delivered.</h1>
        <p>
          Questions about an order or a refund? Click the chat button in the bottom-right corner.
          Try: <em>"Where is my order ORD-1026?"</em> or{' '}
          <em>"I want a refund for ORD-1023, it arrived broken."</em>
          {/* Seed dates move with "today", so an order can leave the 30-day window over time.
              Run `python -m scripts.seed_db` to see which orders are refundable right now. */}
        </p>
      </main>
      <ChatWidget />
    </div>
  )
}

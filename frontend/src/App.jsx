import { useEffect, useState } from 'react'
import AdminPage from './AdminPage.jsx'
import StorePage from './StorePage.jsx'

// Two pages, chosen by the part of the URL after "#": "#/admin" = staff inbox, anything
// else = the store with the chat widget. A hash route needs no router library and works on
// a static host like S3 (Step 13): the server always serves index.html, the browser does the rest.
function currentPage() {
  return window.location.hash.startsWith('#/admin') ? 'admin' : 'store'
}

export default function App() {
  const [page, setPage] = useState(currentPage)

  useEffect(() => {
    const onHashChange = () => setPage(currentPage())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange) // cleanup
  }, [])

  return page === 'admin' ? <AdminPage /> : <StorePage />
}

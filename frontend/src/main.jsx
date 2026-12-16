import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'
import App from './App.jsx'

// StrictMode (dev only) runs effects twice on purpose, to catch effects that forget to clean
// up (e.g. a polling timer that keeps running). Our effects all return a cleanup function.
createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

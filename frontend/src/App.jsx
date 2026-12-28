import { useEffect, useState } from 'react'
import TurbineBladeCanvas from './components/TurbineBladeCanvas'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'

function App() {
  const [timeStep, setTimeStep] = useState(0)
  const [meshView, setMeshView] = useState('heatmap')
  const [gridData, setGridData] = useState(null)
  const [gridError, setGridError] = useState(null)
  const [apiStatus, setApiStatus] = useState('checking')
  const [resetSignal, setResetSignal] = useState(0)

  useEffect(() => {
    // 1. Check FastAPI backend health
    fetch(`${API_BASE}/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data) => {
        console.log('Backend /health connected:', data)
        setApiStatus(data.status === 'ok' ? 'online' : 'offline')
      })
      .catch(() => {
        setApiStatus('offline')
      })

    // 2. Load the coordinate and temperature grids from the API.
    // Normalize the API's nested grid-data shape for the visualization components.
    fetch(`${API_BASE}/api/grid-data`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data) => {
        if (!data?.coordinates || !Array.isArray(data?.temperatures)) {
          throw new Error('Unexpected /api/grid-data response format')
        }
        setGridData({
          ...data.coordinates,
          temperature: data.temperatures,
        })
      })
      .catch((err) => {
        console.warn('Backend grid-data unavailable; using local grid:', err)
        fetch('/coordinate_grid.json')
          .then((res) => {
            if (!res.ok) throw new Error(`HTTP ${res.status}`)
            return res.json()
          })
          .then((data) => setGridData(data))
          .catch((fallbackError) => {
            console.error('Failed to load local coordinate grid:', fallbackError)
            setGridError(fallbackError.message)
          })
      })
  }, [])

  const temps = Array.isArray(gridData?.temperature) ? gridData.temperature : []
  const minTemp = temps.length ? Math.min(...temps).toFixed(1) : '--'
  const maxTemp = temps.length ? Math.max(...temps).toFixed(1) : '--'
  const pointCount = gridData?.points?.length ?? 0
  const shapeLabel = Array.isArray(gridData?.shape) ? gridData.shape.join('×') : '--'

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <h1>AeroTwin — 3D Turbine Blade Digital Twin</h1>
        <span className="status-badge">
          {gridError
            ? 'Grid Error'
            : apiStatus === 'online'
            ? 'API: Online | Grid Loaded'
            : gridData
            ? 'Grid Loaded (Local)'
            : 'Loading...'}
        </span>
      </header>

      <div className="dashboard-body">
        <aside className="sidebar">
          <h2>Simulation Controls</h2>
          <div className="control-group">
            <label>Time Step (t): {timeStep}s</label>
            <input
              type="range"
              min="0"
              max="10"
              step="0.5"
              value={timeStep}
              onChange={(e) => setTimeStep(e.target.value)}
            />
          </div>

          <div className="control-group">
            <label>Visualization Mode</label>
            <select value={meshView} onChange={(e) => setMeshView(e.target.value)}>
              <option value="heatmap">Thermal Heatmap</option>
              <option value="wireframe">3D Mesh Wireframe</option>
              <option value="stress">Thermal Stress</option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => setResetSignal((prev) => prev + 1)}
            style={{
              width: '100%',
              padding: '8px 12px',
              marginBottom: '16px',
              borderRadius: '8px',
              border: '1px solid #38bdf8',
              background: '#0f172a',
              color: '#38bdf8',
              cursor: 'pointer',
              fontWeight: 600,
            }}
          >
            Reset Camera
          </button>

          <div className="metrics-box">
            <h3>Blade Telemetry</h3>
            {gridError ? (
              <p style={{ color: '#f87171' }}>Error: {gridError}</p>
            ) : (
              <>
                <p>Max Temp: {maxTemp} K</p>
                <p>Min Temp: {minTemp} K</p>
                <p>
                  Grid Points: {pointCount} ({shapeLabel})
                </p>
                <p>Backend API: {apiStatus === 'online' ? 'Connected' : 'Local Fallback'}</p>
              </>
            )}

            <div style={{ marginTop: '12px' }}>
              <p style={{ fontSize: '0.85rem', marginBottom: '6px' }}>Thermal Legend</p>
              <div
                style={{
                  height: '10px',
                  borderRadius: '6px',
                  background: 'linear-gradient(to right, #0000ff, #00ff00, #ffff00, #ff0000)',
                }}
              />
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.75rem',
                  marginTop: '4px',
                  opacity: 0.85,
                }}
              >
                <span>{minTemp} K</span>
                <span>{maxTemp} K</span>
              </div>
            </div>
          </div>
        </aside>

        <main className="canvas-area">
          <div style={{ marginBottom: '12px' }}>
            <p>
              Active Mode: <strong>{meshView}</strong> | Time: <strong>{timeStep}s</strong>
            </p>
          </div>
          <TurbineBladeCanvas meshView={meshView} gridData={gridData} resetSignal={resetSignal} />
        </main>
      </div>
    </div>
  )
}

export default App

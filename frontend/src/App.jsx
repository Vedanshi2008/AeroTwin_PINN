import { useEffect, useState } from 'react'
import TurbineBladeCanvas from './components/TurbineBladeCanvas'
import './App.css'

function App() {
  const [timeStep, setTimeStep] = useState(0)
  const [meshView, setMeshView] = useState('heatmap')
  const [gridData, setGridData] = useState(null)
  const [gridError, setGridError] = useState(null)

  useEffect(() => {
    fetch('/coordinate_grid.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data) => {
        console.log('Loaded coordinate_grid.json:', {
          shape: data.shape,
          columns: data.columns,
          scalar_columns: data.scalar_columns,
          totalPoints: data.points?.length ?? 0,
          totalTemps: data.temperature?.length ?? 0,
          samplePoint: data.points?.[0],
          sampleTemp: data.temperature?.[0],
        })
        setGridData(data)
      })
      .catch((err) => {
        console.error('Failed to load coordinate_grid.json:', err)
        setGridError(err.message)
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
          {gridError ? 'Grid Error' : gridData ? 'Grid Loaded' : 'Loading Grid...'}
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
              </>
            )}
          </div>
        </aside>

        <main className="canvas-area">
          <div style={{ marginBottom: '12px' }}>
            <p>
              Active Mode: <strong>{meshView}</strong> | Time: <strong>{timeStep}s</strong>
            </p>
          </div>
          <TurbineBladeCanvas meshView={meshView} gridData={gridData} />
        </main>
      </div>
    </div>
  )
}

export default App

import { useState } from 'react'
import './App.css'

function App() {
  const [timeStep, setTimeStep] = useState(0)
  const [meshView, setMeshView] = useState('heatmap')

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <h1>AeroTwin — 3D Turbine Blade Digital Twin</h1>
        <span className="status-badge">PINN Engine: Ready</span>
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
            <p>Max Temp: 1,180 K</p>
            <p>Min Temp: 420 K</p>
            <p>Grid Points: 1,000 (10×10×10)</p>
          </div>
        </aside>

        <main className="canvas-area">
          <div className="canvas-placeholder">
            <h2>3D Turbine Blade Viewport</h2>
            <p>Active Mode: <strong>{meshView}</strong> | Time: <strong>{timeStep}s</strong></p>
            <p className="subtext">(Three.js 3D WebGL mesh will be mounted here in Day 3)</p>
          </div>
        </main>
      </div>
    </div>
  )
}

export default App
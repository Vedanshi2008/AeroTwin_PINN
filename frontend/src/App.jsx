
import { useEffect, useState } from 'react'
import './App.css'

function getTemperatureColor(value, minimum, maximum) {
  const range = maximum - minimum
  const normalized = range > 0 ? (value - minimum) / range : 0.5
  const hue = 240 - normalized * 240

  return `hsl(${hue}, 90%, 55%)`
}

function App() {
  const [timeStep, setTimeStep] = useState(0)
  const [metadata, setMetadata] = useState(null)
  const [temperatureData, setTemperatureData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Load grid metadata from the FastAPI backend.
  useEffect(() => {
    fetch('/api/metadata')
      .then((response) => {
        if (!response.ok) {
          throw new Error('Could not load PINN metadata.')
        }
        return response.json()
      })
      .then(setMetadata)
      .catch((err) => setError(err.message))
  }, [])

  // Load the temperature field whenever the selected time changes.
  useEffect(() => {
    let cancelled = false

    async function loadTemperature() {
      setLoading(true)
      setError('')

      try {
        const response = await fetch(
          `/api/temperature?time_s=${timeStep}`
        )

        if (!response.ok) {
          const result = await response.json()
          throw new Error(result.detail || 'Could not load temperature data.')
        }

        const result = await response.json()

        if (!cancelled) {
          setTemperatureData(result)
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message)
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadTemperature()

    return () => {
      cancelled = true
    }
  }, [timeStep])

  const gridRows = temperatureData?.temperature_K || []
  const minimum = temperatureData?.minimum_temperature_K ?? 0
  const maximum = temperatureData?.maximum_temperature_K ?? 0

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <h1>AeroTwin — PINN Thermal Digital Twin</h1>
        <span className="status-badge">
          {error ? 'Connection Error' : loading ? 'Loading...' : 'PINN Connected'}
        </span>
      </header>

      <div className="dashboard-body">
        <aside className="sidebar">
          <h2>Simulation Controls</h2>

          <div className="control-group">
            <label>Time Step: {timeStep} seconds</label>

            <input
              type="range"
              min="0"
              max="10"
              step="1"
              value={timeStep}
              onChange={(event) => setTimeStep(Number(event.target.value))}
            />

            <div className="range-labels">
              <span>0 s</span>
              <span>10 s</span>
            </div>
          </div>

          <div className="metrics-box">
            <h3>Temperature Telemetry</h3>

            <p>
              Maximum: <strong>{temperatureData ? `${maximum.toFixed(2)} K` : '--'}</strong>
            </p>

            <p>
              Minimum: <strong>{temperatureData ? `${minimum.toFixed(2)} K` : '--'}</strong>
            </p>

            <p>
              Grid Points: <strong>{metadata?.prediction_count ?? '--'}</strong>
            </p>

            <p>
              Training Epochs: <strong>{metadata?.training_epochs ?? '--'}</strong>
            </p>
          </div>

          <div className="metrics-box">
            <h3>Dataset Information</h3>
            <p>Domain: 2D heat-transfer field</p>
            <p>Temperature Unit: Kelvin</p>
            <p>Model: Physics-Informed Neural Network</p>
          </div>
        </aside>

        <main className="canvas-area">
          <section className="heatmap-panel">
            <div className="heatmap-heading">
              <div>
                <h2>Predicted Temperature Field</h2>
                <p>PINN simulation at t = {timeStep} seconds</p>
              </div>
            </div>

            {error && <p className="error-message">{error}</p>}

            {loading && <p className="loading-message">Loading temperature field...</p>}

            {!loading && !error && gridRows.length > 0 && (
              <>
                <div className="heatmap-container">
                  <div
                    className="heatmap-grid"
                    style={{
                      gridTemplateColumns: `repeat(${temperatureData.grid_columns}, minmax(0, 1fr))`,
                    }}
                  >
                    {gridRows.flatMap((row, rowIndex) =>
                      row.map((value, columnIndex) => (
                        <div
                          key={`${rowIndex}-${columnIndex}`}
                          className="heatmap-cell"
                          style={{
                            backgroundColor: getTemperatureColor(
                              value,
                              minimum,
                              maximum
                            ),
                          }}
                          title={`X: ${temperatureData.x_coordinates_m[columnIndex].toFixed(3)} m | Y: ${temperatureData.y_coordinates_m[rowIndex].toFixed(3)} m | Temperature: ${value.toFixed(2)} K`}
                        />
                      ))
                    )}
                  </div>
                </div>

                <div className="heatmap-legend">
                  <span>{minimum.toFixed(1)} K</span>
                  <div className="legend-gradient" />
                  <span>{maximum.toFixed(1)} K</span>
                </div>
              </>
            )}
          </section>
        </main>
      </div>
    </div>
  )
}

export default App

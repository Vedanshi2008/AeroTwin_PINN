import { useEffect, useMemo, useRef, useState } from 'react'
import TurbineBladeCanvas from './components/TurbineBladeCanvas'
import {
  ERROR_SCALE,
  FIELD_MODES,
  THERMAL_SCALE,
  getThermalValue,
} from './thermalData'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'
const MAX_TIME = 10
const TIME_STEP = 0.5
const SPEED_OPTIONS = [0.5, 1, 2]
const MODE_OPTIONS = [
  { value: FIELD_MODES.PINN, label: 'PINN Prediction' },
  { value: FIELD_MODES.REFERENCE, label: 'Reference Grid' },
  { value: FIELD_MODES.ERROR, label: 'Absolute Error' },
]

function formatTemperature(value, mode) {
  if (mode === FIELD_MODES.ERROR) {
    return `${value.toFixed(1)} ΔK / ${value.toFixed(1)} Δ°C`
  }

  return `${value.toFixed(1)} K / ${(value - 273.15).toFixed(1)} °C`
}

function MetricValue({ label, value, mode }) {
  return (
    <div className="metric-row">
      <span>{label}</span>
      <strong>{formatTemperature(value, mode)}</strong>
    </div>
  )
}

function App() {
  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState(1)
  const [fieldMode, setFieldMode] = useState(FIELD_MODES.PINN)
  const [showMesh, setShowMesh] = useState(false)
  const [autoRotate, setAutoRotate] = useState(false)
  const [apiStatus, setApiStatus] = useState('checking')
  const [gridData, setGridData] = useState(null)
  const [gridStatus, setGridStatus] = useState('loading')
  const [resetSignal, setResetSignal] = useState(0)
  const timeRef = useRef(0)

  const updateTime = (nextValue) => {
    const clamped = Math.max(0, Math.min(MAX_TIME, Number(nextValue.toFixed(1))))
    timeRef.current = clamped
    setCurrentTime(clamped)
  }

  useEffect(() => {
    const controller = new AbortController()

    const loadLocalGrid = () =>
      fetch('/coordinate_grid.json', { signal: controller.signal })
        .then((response) => {
          if (!response.ok) {
            throw new Error(`HTTP ${response.status}`)
          }
          return response.json()
        })
        .then((data) => {
          if (!Array.isArray(data?.points)) {
            throw new Error('Unexpected local coordinate grid response format')
          }
          setGridData(data)
          setGridStatus('ready')
        })
        .catch((error) => {
          if (error.name !== 'AbortError') {
            setGridStatus('unavailable')
          }
        })

    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`)
        }
        return response.json()
      })
      .then((data) => {
        const connected = data.status === 'ok'
        setApiStatus(connected ? 'online' : 'offline')
        if (!connected) {
          loadLocalGrid()
          return
        }

        fetch(`${API_BASE}/api/grid-data`, { signal: controller.signal })
          .then((response) => {
            if (!response.ok) {
              throw new Error(`HTTP ${response.status}`)
            }
            return response.json()
          })
          .then((grid) => {
            if (!Array.isArray(grid?.coordinates?.points) || !Array.isArray(grid?.temperatures)) {
              throw new Error('Unexpected grid-data response format')
            }
            setGridData({
              ...grid.coordinates,
              temperature: grid.temperatures,
            })
            setGridStatus('ready')
          })
          .catch((error) => {
            if (error.name !== 'AbortError') {
              loadLocalGrid()
            }
          })
      })
      .catch((error) => {
        if (error.name !== 'AbortError') {
          setApiStatus('offline')
          loadLocalGrid()
        }
      })

    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!isPlaying) {
      return undefined
    }

    const tickMs = Math.round(100 / playbackSpeed)
    const interval = window.setInterval(() => {
      const nextTime = Math.min(MAX_TIME, Number((timeRef.current + 0.1).toFixed(1)))
      timeRef.current = nextTime
      setCurrentTime(nextTime)
      if (nextTime >= MAX_TIME) {
        setIsPlaying(false)
      }
    }, tickMs)

    return () => window.clearInterval(interval)
  }, [isPlaying, playbackSpeed])

  const readings = useMemo(
    () =>
      Array.from({ length: 90 }, (_, index) => {
        const slice = index % 30
        const crossSection = Math.floor(index / 30) / 2
        return getThermalValue(fieldMode, currentTime, slice / 29, crossSection)
      }),
    [currentTime, fieldMode],
  )
  const telemetry = useMemo(() => {
    const total = readings.reduce((sum, value) => sum + value, 0)
    return {
      minimum: Math.min(...readings),
      mean: total / readings.length,
      maximum: Math.max(...readings),
    }
  }, [readings])
  const temperatureMaximum = useMemo(
    () =>
      Math.max(
        ...Array.from({ length: 30 }, (_, index) =>
          getThermalValue(FIELD_MODES.PINN, currentTime, index / 29, 0.5),
        ),
      ),
    [currentTime],
  )
  const errorMode = fieldMode === FIELD_MODES.ERROR
  const legend = errorMode ? ERROR_SCALE : THERMAL_SCALE
  const gridPointCount = gridData?.points?.length
  const gridShape = Array.isArray(gridData?.shape) ? gridData.shape.join(' × ') : null
  const apiLabel =
    apiStatus === 'online'
      ? 'API: Connected'
      : apiStatus === 'offline'
        ? 'API: Offline'
        : 'API: Checking'

  return (
    <div className="dashboard">
      <header className="topbar">
        <a className="brand" href="/" aria-label="AeroTwin dashboard">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" fill="none">
              <path d="M16 5v22M5 16h22M8.2 8.2l15.6 15.6M23.8 8.2 8.2 23.8" />
              <circle cx="16" cy="16" r="3.4" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>AeroTwin</strong>
            <span>Turbine Blade Thermal Digital Twin</span>
          </span>
        </a>

        <div className="header-status" aria-label="System status">
          <span className={`status-pill api-status ${apiStatus}`}>
            <span className="status-dot" />
            {apiLabel}
          </span>
          <span className="status-pill model-status">
            <span className="status-dot" />
            Thermal Model: Active
          </span>
        </div>
      </header>

      <div className="dashboard-layout">
        <aside className="sidebar" aria-label="Controls and telemetry">
          <div className="sidebar-heading">
            <div>
              <span className="eyebrow">ENGINEERING CONSOLE</span>
              <h1>Blade analysis</h1>
            </div>
            <span className="unit-tag">TB-01</span>
          </div>

          <section className="panel spec-panel" aria-labelledby="spec-heading">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">COMPONENT</span>
                <h2 id="spec-heading">Blade mesh specifications</h2>
              </div>
              <span className="panel-icon" aria-hidden="true">◈</span>
            </div>
            <div className="spec-grid">
              <div className="spec-item">
                <span>Slices along height</span>
                <strong>30</strong>
              </div>
              <div className="spec-item">
                <span>Vertices</span>
                <strong>2,842</strong>
              </div>
              <div className="spec-item">
                <span>Triangles</span>
                <strong>4,960</strong>
              </div>
              <div className="spec-item">
                <span>Root to tip twist</span>
                <strong>28°</strong>
              </div>
            </div>
            <div className="spec-source-row">
              <span>Grid points</span>
              <strong>
                {gridStatus === 'unavailable'
                  ? 'Unavailable'
                  : gridStatus === 'loading'
                    ? 'Loading…'
                    : `${gridPointCount?.toLocaleString() ?? 0} (${gridShape ?? '—'})`}
              </strong>
            </div>
          </section>

          <section className="panel" aria-labelledby="view-heading">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">VIEWPORT</span>
                <h2 id="view-heading">View controls</h2>
              </div>
              <span className="panel-icon" aria-hidden="true">⌖</span>
            </div>
            <div className="toggle-list">
              <label className="toggle-row">
                <span>
                  <strong>Show mesh (wireframe)</strong>
                  <small>Wireframe overlay</small>
                </span>
                <input
                  type="checkbox"
                  checked={showMesh}
                  onChange={(event) => setShowMesh(event.target.checked)}
                />
                <span className="toggle-track" aria-hidden="true" />
              </label>
              <label className="toggle-row">
                <span>
                  <strong>Auto-rotate blade</strong>
                  <small>Continuous rotation</small>
                </span>
                <input
                  type="checkbox"
                  checked={autoRotate}
                  onChange={(event) => setAutoRotate(event.target.checked)}
                />
                <span className="toggle-track" aria-hidden="true" />
              </label>
            </div>
            <button
              className="secondary-button reset-camera-button"
              type="button"
              onClick={() => setResetSignal((signal) => signal + 1)}
            >
              <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                <path d="M3.5 8.2A6.7 6.7 0 1 1 3.9 13M3.5 3.8v4.7h4.7" />
              </svg>
              Reset Camera
            </button>
          </section>

          <section className="panel" aria-labelledby="field-heading">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">THERMAL ANALYSIS</span>
                <h2 id="field-heading">Thermal field</h2>
              </div>
              <span className="panel-icon" aria-hidden="true">◉</span>
            </div>
            <fieldset className="mode-options">
              <legend className="visually-hidden">Thermal field mode</legend>
              {MODE_OPTIONS.map((option) => (
                <label className="mode-option" key={option.value}>
                  <input
                    type="radio"
                    name="thermal-field"
                    value={option.value}
                    checked={fieldMode === option.value}
                    onChange={() => setFieldMode(option.value)}
                  />
                  <span className="radio-mark" aria-hidden="true" />
                  <span>{option.label}</span>
                </label>
              ))}
            </fieldset>
          </section>

          <section className="panel timeline-panel" aria-labelledby="timeline-heading">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">TRANSIENT RESPONSE</span>
                <h2 id="timeline-heading">Simulation timeline</h2>
              </div>
              <span className="panel-icon" aria-hidden="true">◷</span>
            </div>
            <div className="timeline-value">
              <span>Simulation time</span>
              <strong>Time: {currentTime.toFixed(1)} s <span>/ 10.0 s</span></strong>
            </div>
            <input
              className="timeline-slider"
              type="range"
              min="0"
              max={MAX_TIME}
              step="0.1"
              value={currentTime}
              aria-label="Simulation time in seconds"
              onChange={(event) => updateTime(Number(event.target.value))}
            />
            <div className="range-labels">
              <span>0.0 s</span>
              <span>10.0 s</span>
            </div>

            <div className="timeline-actions">
              <button
                className="secondary-button"
                type="button"
                aria-label="Step backward 0.5 seconds"
                disabled={currentTime <= 0}
                onClick={() => {
                  setIsPlaying(false)
                  updateTime(timeRef.current - TIME_STEP)
                }}
              >
                −0.5 s
              </button>
              <button
                className="primary-button"
                type="button"
                onClick={() => {
                  if (currentTime >= MAX_TIME) {
                    updateTime(0)
                  }
                  setIsPlaying((playing) => !playing)
                }}
              >
                {isPlaying ? (
                  <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
                    <path d="M6 4.5h3v11H6zM11 4.5h3v11h-3z" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
                    <path d="M6.2 4.4v11.2L15.5 10z" />
                  </svg>
                )}
                {isPlaying ? 'Pause' : 'Play'}
              </button>
              <button
                className="secondary-button"
                type="button"
                aria-label="Step forward 0.5 seconds"
                disabled={currentTime >= MAX_TIME}
                onClick={() => {
                  setIsPlaying(false)
                  updateTime(timeRef.current + TIME_STEP)
                }}
              >
                +0.5 s
              </button>
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '8px',
                marginTop: '10px',
              }}
            >
              <div style={{ display: 'flex', gap: '6px' }}>
                {SPEED_OPTIONS.map((speed) => (
                  <button
                    key={speed}
                    className={playbackSpeed === speed ? 'primary-button' : 'secondary-button'}
                    type="button"
                    style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                    onClick={() => setPlaybackSpeed(speed)}
                  >
                    {speed}×
                  </button>
                ))}
              </div>
              <button
                className="secondary-button"
                type="button"
                style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                onClick={() => {
                  setIsPlaying(false)
                  updateTime(0)
                }}
              >
                Reset
              </button>
            </div>
          </section>

          <section className="panel telemetry-panel" aria-labelledby="telemetry-heading">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">FIELD MONITOR</span>
                <h2 id="telemetry-heading">Thermal telemetry</h2>
              </div>
              <span className={`condition-pill ${temperatureMaximum > 335 ? 'alert' : 'normal'}`}>
                <span className="status-dot" />
                {temperatureMaximum > 335 ? 'Hotspot Alert' : 'Normal'}
              </span>
            </div>

            <div className="legend">
              <div className="legend-title">
                <span>{errorMode ? 'Absolute error' : 'Temperature'}</span>
                <span>{errorMode ? 'ΔK' : 'K'}</span>
              </div>
              <div className={`legend-gradient ${errorMode ? 'error-gradient' : ''}`} />
              <div className="legend-labels">
                <span>{legend.minimum.toFixed(1)} {errorMode ? 'ΔK' : 'K'}</span>
                <span>{legend.maximum.toFixed(1)} {errorMode ? 'ΔK' : 'K'}</span>
              </div>
            </div>

            <div className="metric-list">
              <MetricValue label={errorMode ? 'Lowest error' : 'Coolest point'} value={telemetry.minimum} mode={fieldMode} />
              <MetricValue
                label={errorMode ? 'Mean error' : 'Mean temperature'}
                value={telemetry.mean}
                mode={fieldMode}
              />
              <MetricValue label={errorMode ? 'Highest error' : 'Hottest point'} value={telemetry.maximum} mode={fieldMode} />
            </div>
          </section>
          <p className="sidebar-footnote">
            <span className="status-dot" />
            Blade thermal field updated with simulation time
          </p>
        </aside>

        <main className="workspace" aria-label="Interactive turbine blade viewport">
          <div className="viewport-toolbar">
            <div>
              <span className="viewport-kicker">3D VIEWPORT</span>
              <strong>{MODE_OPTIONS.find((option) => option.value === fieldMode)?.label}</strong>
            </div>
            <div className="viewport-indicators">
              <span className="view-indicator"><span className="status-dot" /> 3D scene active</span>
              <span className="view-indicator">Orbit · Pan · Zoom</span>
            </div>
          </div>
          <TurbineBladeCanvas
            fieldMode={fieldMode}
            currentTime={currentTime}
            showMesh={showMesh}
            autoRotate={autoRotate}
            resetSignal={resetSignal}
          />
          <div className="viewport-caption">
            <span>TB-01 <i /> Thermal surface</span>
            <span>Hover over blade to inspect local field</span>
          </div>
        </main>
      </div>
    </div>
  )
}

export default App

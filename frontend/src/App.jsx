import { useEffect, useMemo, useState } from 'react'
import {
  getHealth,
  getMetadata,
  getModelInfo,
  getTemperatureGrid,
  getTemperatureVolumeGrid,
} from './api/client'
import TurbineBladeCanvas from './components/TurbineBladeCanvas'
import TemperatureVolumeView from './components/TemperatureVolumeView'
import { BladeOutputTable } from './components/TemperatureViews'
import { ENGINE_COMPONENTS } from './components/engineComponents'
import {
  TemperatureComparison,
  TemperatureField,
  TemperatureProfile,
} from './components/TemperatureViews'
import './App.css'

const VISUALIZATION_MODES = [
  { id: 'engine', label: 'Engine + thermal proxy' },
  { id: 'wireframe', label: 'Engine wireframe' },
  { id: 'field', label: '2D temperature field' },
  { id: 'surface3d', label: '3D temperature surface' },
  { id: 'slice3d', label: '3D orthogonal slices' },
  { id: 'bladeOutputs', label: 'Per-blade output table' },
  { id: 'comparison', label: 'Compare with t = 0' },
  { id: 'profile', label: 'Midspan profile' },
]

function App() {
  const [health, setHealth] = useState(null)
  const [metadata, setMetadata] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [initializationError, setInitializationError] = useState('')
  const [modelInfoError, setModelInfoError] = useState('')
  const [volumeError, setVolumeError] = useState('')
  const [selectedTimeIndex, setSelectedTimeIndex] = useState(-1)
  const [temperatureSlices, setTemperatureSlices] = useState(null)
  const [temperatureVolumeGrid, setTemperatureVolumeGrid] = useState(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState(1)
  const [visualizationMode, setVisualizationMode] = useState('engine')
  const [selectedComponentId, setSelectedComponentId] = useState('turbine_hpt')
  const [casingVisible, setCasingVisible] = useState(true)
  const [resetSignal, setResetSignal] = useState(0)
  const [probe, setProbe] = useState(null)

  useEffect(() => {
    const controller = new AbortController()

    Promise.all([getHealth(controller.signal), getMetadata(controller.signal)])
      .then(([healthResponse, gridMetadata]) => {
        setHealth(healthResponse)
        if (!healthResponse.grid_available) {
          throw new Error(healthResponse.detail || 'The prediction grid is unavailable.')
        }
        setMetadata(gridMetadata)
        return getTemperatureGrid(gridMetadata, controller.signal)
      })
      .then((slices) => {
        setTemperatureSlices(slices)
        setSelectedTimeIndex(0)
      })
      .catch((error) => {
        if (!controller.signal.aborted) setInitializationError(error.message)
      })

    getModelInfo(controller.signal)
      .then(setModelInfo)
      .catch((error) => {
        if (!controller.signal.aborted) setModelInfoError(error.message)
      })

    return () => controller.abort()
  }, [])

  const times = useMemo(
    () => metadata?.time_coordinates_s ?? [],
    [metadata],
  )
  const selectedTime = times[selectedTimeIndex]
  const temperatureSlice = temperatureSlices?.[selectedTimeIndex] ?? null
  const referenceSlice = temperatureSlices?.[0] ?? null
  const sliceLoading = selectedTime !== undefined && temperatureSlice === null
  const activeProbe = probe?.time === selectedTime ? probe : null

  useEffect(() => {
    const volumeMode = ['surface3d', 'slice3d', 'bladeOutputs'].includes(visualizationMode)
    if (
      !metadata
      || !volumeMode
      || temperatureVolumeGrid?.grid_version === metadata.grid_version
      || volumeError
    ) return undefined

    const controller = new AbortController()
    getTemperatureVolumeGrid(metadata, controller.signal)
      .then(setTemperatureVolumeGrid)
      .catch((error) => {
        if (!controller.signal.aborted) setVolumeError(error.message)
      })
    return () => controller.abort()
  }, [metadata, visualizationMode, temperatureVolumeGrid, volumeError])

  useEffect(() => {
    if (!isPlaying || times.length < 2) return undefined

    const interval = window.setInterval(() => {
      setSelectedTimeIndex((index) => (index + 1) % times.length)
    }, 1000 / playbackSpeed)

    return () => window.clearInterval(interval)
  }, [isPlaying, playbackSpeed, times.length])

  const selectedComponent = useMemo(
    () => ENGINE_COMPONENTS.find((component) =>
      selectedComponentId === component.id
      || selectedComponentId.startsWith(`${component.id}_`),
    ),
    [selectedComponentId],
  )
  const volumeLoading = ['surface3d', 'slice3d', 'bladeOutputs'].includes(visualizationMode)
    && !temperatureVolumeGrid
    && !volumeError
  const selectedVolume = useMemo(() => {
    if (!temperatureVolumeGrid || selectedTimeIndex < 0) return null
    return {
      time_s: selectedTime,
      temperature_K: temperatureVolumeGrid.temperature_volume_K[selectedTimeIndex],
      x_coordinates_m: temperatureVolumeGrid.x_coordinates_m,
      y_coordinates_m: temperatureVolumeGrid.y_coordinates_m,
      z_coordinates_m: temperatureVolumeGrid.z_coordinates_m,
      shape: temperatureVolumeGrid.grid_shape.slice(1),
      minimum_temperature_K: temperatureVolumeGrid.minimum_temperature_K_by_time[selectedTimeIndex],
      maximum_temperature_K: temperatureVolumeGrid.maximum_temperature_K_by_time[selectedTimeIndex],
      temperature_unit: temperatureVolumeGrid.temperature_unit,
      grid_version: temperatureVolumeGrid.volume_version,
      generation_method: temperatureVolumeGrid.generation_method,
    }
  }, [selectedTime, selectedTimeIndex, temperatureVolumeGrid])

  const statusLabel = initializationError
    ? 'Grid unavailable'
    : health?.grid_available
      ? 'API online · PINN grid ready'
      : 'Connecting to API'

  function changeTime(index) {
    setSelectedTimeIndex(Number(index))
    setIsPlaying(false)
    setProbe(null)
  }

  return (
    <div className="app-shell">
      <header className="top-header">
        <div>
          <p className="eyebrow">Synthetic 2D thermal PINN demonstrator</p>
          <h1>AeroTwin Engine Explorer</h1>
        </div>
        <div className={`api-status ${health?.grid_available ? 'online' : ''}`} role="status">
          <span className="status-dot" />
          {statusLabel}
        </div>
      </header>

      <div className="workspace">
        <aside className="control-sidebar">
          <section className="control-section">
            <h2>Simulation timeline</h2>
            <label className="time-readout" htmlFor="time-slider">
              {selectedTime === undefined ? 'Loading time…' : `Time: ${selectedTime} s`}
            </label>
            <input
              id="time-slider"
              aria-label="PINN prediction time in seconds"
              type="range"
              min="0"
              max={Math.max(0, times.length - 1)}
              step="1"
              value={Math.max(0, selectedTimeIndex)}
              disabled={!metadata || sliceLoading}
              onChange={(event) => changeTime(event.target.value)}
            />
            <div className="range-labels">
              <span>{times[0] ?? 0} s</span>
              <span>{times.at(-1) ?? 0} s</span>
            </div>
            <div className="playback-controls">
              <button
                type="button"
                className="primary-button"
                disabled={!metadata || sliceLoading}
                onClick={() => setIsPlaying((playing) => !playing)}
              >
                {isPlaying ? 'Pause' : 'Play'}
              </button>
              <label>
                Speed
                <select
                  aria-label="Playback speed"
                  value={playbackSpeed}
                  onChange={(event) => setPlaybackSpeed(Number(event.target.value))}
                >
                  <option value="1">1×</option>
                  <option value="2">2×</option>
                </select>
              </label>
            </div>
            <p className="small-note">Playback follows the saved integer-second samples.</p>
          </section>

          <section className="control-section">
            <h2>Engine components</h2>
            <div className="component-tree" role="group" aria-label="Select engine component">
              {ENGINE_COMPONENTS.map((component) => (
                <button
                  type="button"
                  key={component.id}
                  className={selectedComponent?.id === component.id ? 'component-option selected' : 'component-option'}
                  aria-pressed={selectedComponent?.id === component.id}
                  onClick={() => setSelectedComponentId(component.id)}
                >
                  <span className="component-marker" />
                  {component.label}
                </button>
              ))}
            </div>
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={casingVisible}
                onChange={(event) => setCasingVisible(event.target.checked)}
              />
              Show cutaway casing
            </label>
            <button
              type="button"
              className="secondary-button reset-button"
              onClick={() => setResetSignal((signal) => signal + 1)}
            >
              Reset camera
            </button>
          </section>

          <section className="control-section">
            <h2>Visualization</h2>
            <label htmlFor="visualization-mode">View mode</label>
            <select
              id="visualization-mode"
              value={visualizationMode}
              onChange={(event) => setVisualizationMode(event.target.value)}
            >
              {VISUALIZATION_MODES.map((mode) => (
                <option key={mode.id} value={mode.id}>{mode.label}</option>
              ))}
              <option value="stress" disabled>Thermal stress (not calculated)</option>
            </select>
            <p className="small-note">
              Thermal stress is unavailable until a material model and structural solver are added.
            </p>
          </section>

          <section className="telemetry-card">
            <h2>Active field</h2>
            {sliceLoading && <p className="loading-message">Loading PINN slice…</p>}
            {initializationError && <p className="error-message" role="alert">{initializationError}</p>}
            {temperatureSlice && (
              <>
                <p><span>Selected part</span><strong>{selectedComponent?.label ?? 'Engine assembly'}</strong></p>
                <p>
                  <span>Mapped field</span>
                  <strong>{selectedVolume ? 'Synthetic 3D volume' : 'HPT blade proxy only'}</strong>
                </p>
                <p>
                  <span>Temperature</span>
                  <strong>
                    {(selectedVolume?.minimum_temperature_K ?? temperatureSlice.minimum_temperature_K).toFixed(1)}
                    –
                    {(selectedVolume?.maximum_temperature_K ?? temperatureSlice.maximum_temperature_K).toFixed(1)} K
                  </strong>
                </p>
                <p>
                  <span>Field grid</span>
                  <strong>
                    {selectedVolume
                      ? selectedVolume.shape.slice().reverse().join(' × ')
                      : `${temperatureSlice.shape[1]} × ${temperatureSlice.shape[0]}`}
                  </strong>
                </p>
                <p>
                  <span>Source</span>
                  <strong>
                    {selectedVolume ? 'Synthetic 3D extension' : 'Synthetic 2D PINN'}
                  </strong>
                </p>
                <p><span>Grid version</span><strong>{temperatureSlice.grid_version}</strong></p>
              </>
            )}
            {modelInfoError && <p className="small-note">Model details unavailable: {modelInfoError}</p>}
          </section>
        </aside>

        <main className="main-content">
          <div className="disclosure-banner">
            <strong>Data scope:</strong> the trained PINN predicts a 2D field.
            The 3D views are a synthetic depth extension, not a trained 3D model or engine measurement.
          </div>

          {initializationError ? (
            <section className="empty-state" role="alert">
              <h2>Dashboard API unavailable</h2>
              <p>{initializationError}</p>
              <p>Start the backend at port 8000 and make sure the saved prediction grid exists.</p>
            </section>
          ) : !temperatureSlice ? (
            <section className="empty-state" aria-live="polite">
              <p>Loading model metadata and the saved PINN grid…</p>
            </section>
          ) : (
            <>
              <div className="visualization-header">
                <div>
                  <p className="eyebrow">Active sample · {temperatureSlice.time_s} seconds</p>
                  <h2>{VISUALIZATION_MODES.find((mode) => mode.id === visualizationMode)?.label}</h2>
                </div>
                <div className="legend" aria-label="Temperature legend in kelvin">
                  <span>
                    {(selectedVolume?.minimum_temperature_K ?? temperatureSlice.minimum_temperature_K).toFixed(1)} K
                  </span>
                  <span className="legend-gradient" />
                  <span>
                    {(selectedVolume?.maximum_temperature_K ?? temperatureSlice.maximum_temperature_K).toFixed(1)} K
                  </span>
                </div>
              </div>

              {(visualizationMode === 'engine' || visualizationMode === 'wireframe') && (
                <div className="visualization-columns">
                  <section className="engine-panel">
                    <div className="panel-heading">
                      <h3>Procedural engine assembly</h3>
                      <span>Selected: {selectedComponent?.label ?? selectedComponentId}</span>
                    </div>
                    <TurbineBladeCanvas
                      mode={visualizationMode}
                      selectedId={selectedComponentId}
                      temperatureSlice={visualizationMode === 'engine' ? temperatureSlice : null}
                      casingVisible={casingVisible}
                      resetSignal={resetSignal}
                      onSelect={setSelectedComponentId}
                    />
                  </section>
                  <div className="field-column">
                    <TemperatureField slice={temperatureSlice} onProbe={setProbe} />
                    <ProbeReadout probe={activeProbe} />
                  </div>
                </div>
              )}

              {visualizationMode === 'field' && (
                <>
                  <TemperatureField slice={temperatureSlice} onProbe={setProbe} />
                  <ProbeReadout probe={activeProbe} />
                </>
              )}

              {(visualizationMode === 'surface3d' || visualizationMode === 'slice3d') && (
                <div className="volume-layout">
                  {volumeError ? (
                    <section className="empty-state" role="alert">
                      <h3>3D synthetic data unavailable</h3>
                      <p>{volumeError}</p>
                      <button type="button" className="secondary-button" onClick={() => setVolumeError('')}>
                        Retry
                      </button>
                    </section>
                  ) : volumeLoading ? (
                    <p className="loading-message">Generating the synthetic 3D field…</p>
                  ) : selectedVolume ? (
                    <TemperatureVolumeView
                      volume={selectedVolume}
                      mode={visualizationMode === 'surface3d' ? 'surface' : 'slices'}
                    />
                  ) : null}
                  {selectedVolume && (
                    <BladeOutputTable slice={temperatureSlice} volume={selectedVolume} />
                  )}
                </div>
              )}

              {visualizationMode === 'bladeOutputs' && (
                volumeError ? (
                  <section className="empty-state" role="alert">
                    <h3>3D synthetic data unavailable</h3>
                    <p>{volumeError}</p>
                    <button type="button" className="secondary-button" onClick={() => setVolumeError('')}>
                      Retry
                    </button>
                  </section>
                ) : volumeLoading ? (
                  <p className="loading-message">Generating the synthetic 3D field…</p>
                ) : selectedVolume ? (
                  <BladeOutputTable slice={temperatureSlice} volume={selectedVolume} />
                ) : null
              )}

              {visualizationMode === 'comparison' && (
                referenceSlice ? (
                  <TemperatureComparison
                    first={referenceSlice}
                    second={temperatureSlice}
                    onProbe={setProbe}
                  />
                ) : (
                  <p className="loading-message">Loading the t = 0 reference slice…</p>
                )
              )}

              {visualizationMode === 'profile' && <TemperatureProfile slice={temperatureSlice} />}

              {activeProbe && (
                <p className="probe-readout" role="status">
                  Probe: x={activeProbe.x.toFixed(4)} m, y={activeProbe.y.toFixed(4)} m,
                  {' '}T={activeProbe.temperature.toFixed(2)} K at t={activeProbe.time} s
                </p>
              )}

              <div className="data-disclosure">
                {modelInfo?.limitations?.[0] ?? 'Synthetic benchmark data; not a validated engine prediction.'}
                {' '}Thermal field version: {temperatureSlice.grid_version}.
                {selectedVolume
                  && ` Synthetic volume ${selectedVolume.grid_version}: ${selectedVolume.generation_method}.`}
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  )
}

function ProbeReadout({ probe }) {
  if (!probe) {
    return <p className="probe-hint">Select a cell in the 2D field to inspect its coordinates and temperature.</p>
  }
  return (
    <p className="probe-hint">
      Last probe: x={probe.x.toFixed(4)} m, y={probe.y.toFixed(4)} m,
      {' '}T={probe.temperature.toFixed(2)} K at t={probe.time} s
    </p>
  )
}

export default App

import { useEffect, useRef, useState } from 'react'
import { ENGINE_BLADE_STAGES } from './engineComponents'

function heatColor(value, minimum, maximum) {
  const normalized = maximum > minimum
    ? Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum)))
    : 0.5
  return `hsl(${240 - normalized * 240}, 90%, 52%)`
}

function TemperatureGrid({ slice, minimum, maximum, onProbe, title }) {
  const canvasRef = useRef(null)
  const [activeCell, setActiveCell] = useState({ row: 0, column: 0 })
  const rows = slice.shape[0]
  const columns = slice.shape[1]

  useEffect(() => {
    const canvas = canvasRef.current
    const context = canvas?.getContext('2d')
    if (!context) return

    context.clearRect(0, 0, columns, rows)
    slice.temperature_K.forEach((values, rowIndex) => {
      values.forEach((temperature, columnIndex) => {
        context.fillStyle = heatColor(temperature, minimum, maximum)
        context.fillRect(columnIndex, rowIndex, 1, 1)
      })
    })
    context.strokeStyle = '#ffffff'
    context.lineWidth = 0.25
    context.strokeRect(activeCell.column, activeCell.row, 1, 1)
  }, [activeCell, columns, maximum, minimum, rows, slice])

  function probeAt(rowIndex, columnIndex) {
    const row = Math.max(0, Math.min(rows - 1, rowIndex))
    const column = Math.max(0, Math.min(columns - 1, columnIndex))
    setActiveCell({ row, column })
    onProbe?.({
      x: slice.x_coordinates_m[column],
      y: slice.y_coordinates_m[row],
      temperature: slice.temperature_K[row][column],
      time: slice.time_s,
    })
  }

  function handleClick(event) {
    const bounds = event.currentTarget.getBoundingClientRect()
    if (!bounds.width || !bounds.height) return
    const column = Math.floor(((event.clientX - bounds.left) / bounds.width) * columns)
    const row = Math.floor(((event.clientY - bounds.top) / bounds.height) * rows)
    probeAt(row, column)
  }

  function handleKeyDown(event) {
    let { row, column } = activeCell
    if (event.key === 'ArrowUp') row -= 1
    else if (event.key === 'ArrowDown') row += 1
    else if (event.key === 'ArrowLeft') column -= 1
    else if (event.key === 'ArrowRight') column += 1
    else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      probeAt(row, column)
      return
    } else return

    event.preventDefault()
    setActiveCell({
      row: Math.max(0, Math.min(rows - 1, row)),
      column: Math.max(0, Math.min(columns - 1, column)),
    })
  }

  return (
    <section className="field-card">
      <div className="field-heading">
        <h3>{title}</h3>
        <span>t = {slice.time_s} s</span>
      </div>
      <canvas
        ref={canvasRef}
        className="temperature-grid"
        role="grid"
        aria-label={`${title} at ${slice.time_s} seconds`}
        width={columns}
        height={rows}
        tabIndex={0}
        onClick={handleClick}
        onKeyDown={handleKeyDown}
      />
      <p className="sr-only">
        Use arrow keys to move across the grid. Press Enter or Space to read a temperature probe.
      </p>
      <div className="field-axis-labels">
        <span>y = {slice.y_coordinates_m[slice.y_coordinates_m.length - 1].toFixed(3)} m</span>
        <span>x: {slice.x_coordinates_m[0].toFixed(3)}–{slice.x_coordinates_m.at(-1).toFixed(3)} m</span>
        <span>y = {slice.y_coordinates_m[0].toFixed(3)} m</span>
      </div>
    </section>
  )
}

export function TemperatureField({ slice, onProbe, title = '2D PINN temperature field' }) {
  return (
    <TemperatureGrid
      slice={slice}
      minimum={slice.minimum_temperature_K}
      maximum={slice.maximum_temperature_K}
      onProbe={onProbe}
      title={title}
    />
  )
}

export function TemperatureComparison({ first, second, onProbe }) {
  const minimum = Math.min(first.minimum_temperature_K, second.minimum_temperature_K)
  const maximum = Math.max(first.maximum_temperature_K, second.maximum_temperature_K)

  return (
    <div className="comparison-grid">
      <TemperatureGrid
        slice={first}
        minimum={minimum}
        maximum={maximum}
        title="Reference slice"
      />
      <TemperatureGrid
        slice={second}
        minimum={minimum}
        maximum={maximum}
        onProbe={onProbe}
        title="Selected slice"
      />
    </div>
  )
}

export function TemperatureProfile({ slice }) {
  const rowIndex = Math.floor(slice.temperature_K.length / 2)
  const values = slice.temperature_K[rowIndex]
  const minimum = Math.min(...values)
  const maximum = Math.max(...values)
  const range = maximum - minimum || 1
  const points = values.map((temperature, index) => {
    const x = 40 + (index / (values.length - 1)) * 520
    const y = 170 - ((temperature - minimum) / range) * 130
    return `${x},${y}`
  }).join(' ')

  return (
    <section className="field-card profile-card">
      <div className="field-heading">
        <h3>Midspan temperature profile</h3>
        <span>t = {slice.time_s} s</span>
      </div>
      <svg
        className="profile-chart"
        viewBox="0 0 600 220"
        role="img"
        aria-label={`Temperature profile across x at y ${slice.y_coordinates_m[rowIndex].toFixed(3)} metres`}
      >
        <line x1="40" y1="170" x2="560" y2="170" className="chart-axis" />
        <line x1="40" y1="30" x2="40" y2="170" className="chart-axis" />
        <polyline points={points} className="profile-line" />
        <text x="40" y="198">{slice.x_coordinates_m[0].toFixed(2)} m</text>
        <text x="520" y="198">{slice.x_coordinates_m.at(-1).toFixed(2)} m</text>
        <text x="46" y="24">
          y = {slice.y_coordinates_m[rowIndex].toFixed(3)} m
        </text>
      </svg>
      <p className="profile-summary">
        {minimum.toFixed(2)}–{maximum.toFixed(2)} K across x at midspan.
      </p>
    </section>
  )
}

export function BladeOutputTable({ slice, volume }) {
  const xMinimum = Math.min(...ENGINE_BLADE_STAGES.map((stage) => stage.x))
  const xMaximum = Math.max(...ENGINE_BLADE_STAGES.map((stage) => stage.x))
  const xLength = slice.x_coordinates_m.length - 1
  const yLength = slice.y_coordinates_m.length - 1
  const zLength = volume.z_coordinates_m.length - 1
  const rows = ENGINE_BLADE_STAGES.flatMap((stage) => {
    const xIndex = Math.round(((stage.x - xMinimum) / (xMaximum - xMinimum)) * xLength)
    return Array.from({ length: stage.count }, (_, bladeIndex) => {
      const angle = (2 * Math.PI * bladeIndex) / stage.count
      const yIndex = Math.round((0.5 + 0.42 * Math.cos(angle)) * yLength)
      const zIndex = Math.round((0.5 + 0.42 * Math.sin(angle)) * zLength)
      return {
        key: `${stage.id}-${bladeIndex}`,
        stage: stage.label,
        blade: `B${String(bladeIndex + 1).padStart(2, '0')}`,
        temperature2d: slice.temperature_K[yIndex][xIndex],
        temperature3d: volume.temperature_K[zIndex][yIndex][xIndex],
        x: slice.x_coordinates_m[xIndex],
        y: slice.y_coordinates_m[yIndex],
        z: volume.z_coordinates_m[zIndex],
      }
    })
  })

  return (
    <section className="field-card blade-output-card">
      <div className="field-heading">
        <h3>Blade output columns</h3>
        <span>t = {slice.time_s} s</span>
      </div>
      <p className="small-note">
        Illustrative samples mapped to stage and blade positions; 3D values use the synthetic depth extension.
      </p>
      <div className="blade-output-scroll">
        <table className="blade-output-table">
          <thead>
            <tr>
              <th scope="col">Stage</th>
              <th scope="col">Blade</th>
              <th scope="col">2D PINN (K)</th>
              <th scope="col">3D synthetic (K)</th>
              <th scope="col">Sample (x, y, z) m</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.key}>
                <td>{row.stage}</td>
                <td>{row.blade}</td>
                <td>{row.temperature2d.toFixed(1)}</td>
                <td>{row.temperature3d.toFixed(1)}</td>
                <td>
                  {row.x.toFixed(3)}, {row.y.toFixed(3)}, {row.z.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

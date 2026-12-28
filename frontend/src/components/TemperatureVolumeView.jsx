import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { Grid, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

function heatColor(value, minimum, maximum) {
  const normalized = maximum > minimum
    ? Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum)))
    : 0.5
  return new THREE.Color().setHSL((1 - normalized) * 0.66, 0.95, 0.5)
}

function createGridGeometry(values, minimum, maximum, positionAt) {
  const rows = values.length
  const columns = values[0].length
  const positions = []
  const colors = []
  const indices = []

  values.forEach((row, rowIndex) => {
    row.forEach((temperature, columnIndex) => {
      positions.push(...positionAt(rowIndex, columnIndex, temperature))
      const color = heatColor(temperature, minimum, maximum)
      colors.push(color.r, color.g, color.b)
    })
  })

  for (let row = 0; row < rows - 1; row += 1) {
    for (let column = 0; column < columns - 1; column += 1) {
      const topLeft = row * columns + column
      const topRight = topLeft + 1
      const bottomLeft = topLeft + columns
      const bottomRight = bottomLeft + 1
      indices.push(topLeft, bottomLeft, topRight, topRight, bottomLeft, bottomRight)
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

function TemperatureMeshes({ volume, mode }) {
  const geometries = useMemo(() => {
    const [depthCount, rows, columns] = volume.shape
    const values = volume.temperature_K
    const min = volume.minimum_temperature_K
    const max = volume.maximum_temperature_K
    const xPosition = (column) => -1 + (2 * column) / (columns - 1)
    const yPosition = (row) => -1 + (2 * row) / (rows - 1)
    const zPosition = (depth) => -1 + (2 * depth) / (depthCount - 1)

    if (mode === 'surface') {
      const middleDepth = Math.floor(depthCount / 2)
      return [{
        geometry: createGridGeometry(
          values[middleDepth],
          min,
          max,
          (row, column, temperature) => {
            const normalized = max > min
              ? (temperature - min) / (max - min)
              : 0.5
            return [xPosition(column), -0.8 + normalized * 1.6, yPosition(row)]
          },
        ),
        opacity: 1,
      }]
    }

    const middleX = Math.floor(columns / 2)
    const middleY = Math.floor(rows / 2)
    const middleZ = Math.floor(depthCount / 2)
    const xyValues = values[middleZ]
    const xzValues = Array.from(
      { length: depthCount },
      (_, depth) => Array.from({ length: columns }, (_, column) => values[depth][middleY][column]),
    )
    const yzValues = Array.from(
      { length: depthCount },
      (_, depth) => Array.from({ length: rows }, (_, row) => values[depth][row][middleX]),
    )

    return [
      {
        geometry: createGridGeometry(
          xyValues,
          min,
          max,
          (row, column) => [xPosition(column), yPosition(row), zPosition(middleZ)],
        ),
        opacity: 0.9,
      },
      {
        geometry: createGridGeometry(
          xzValues,
          min,
          max,
          (depth, column) => [xPosition(column), yPosition(middleY), zPosition(depth)],
        ),
        opacity: 0.8,
      },
      {
        geometry: createGridGeometry(
          yzValues,
          min,
          max,
          (depth, row) => [xPosition(middleX), yPosition(row), zPosition(depth)],
        ),
        opacity: 0.8,
      },
    ]
  }, [mode, volume])

  return geometries.map(({ geometry, opacity }, index) => (
    <mesh key={index} geometry={geometry}>
      <meshStandardMaterial
        vertexColors
        side={THREE.DoubleSide}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  ))
}

export default function TemperatureVolumeView({ volume, mode }) {
  const surfaceMode = mode === 'surface'

  return (
    <section className="field-card volume-card">
      <div className="field-heading">
        <div>
          <h3>{surfaceMode ? '3D temperature surface' : '3D orthogonal temperature slices'}</h3>
          <span>t = {volume.time_s} s · z = {volume.z_coordinates_m[0].toFixed(3)}–{volume.z_coordinates_m.at(-1).toFixed(3)} m</span>
        </div>
        <span>{volume.minimum_temperature_K.toFixed(1)}–{volume.maximum_temperature_K.toFixed(1)} K</span>
      </div>
      <div className="volume-canvas" aria-label="Synthetic 3D temperature field">
        <Canvas camera={{ position: [3, 2.5, 3], fov: 42 }}>
          <color attach="background" args={['#0b1220']} />
          <ambientLight intensity={0.8} />
          <directionalLight position={[4, 6, 5]} intensity={1.2} />
          <TemperatureMeshes volume={volume} mode={mode} />
          <Grid
            position={[0, -1.25, 0]}
            args={[4, 4]}
            cellColor="#223047"
            sectionColor="#334155"
            fadeDistance={10}
          />
          <OrbitControls enableZoom enableRotate enablePan />
        </Canvas>
      </div>
      <p className="small-note">
        {surfaceMode
          ? 'Surface height and color show temperature at the middle depth.'
          : 'Three colored planes show the center x–y, x–z, and y–z slices.'}
        {' '}Synthetic extension of the 2D PINN field; not a trained 3D engine solution.
      </p>
    </section>
  )
}

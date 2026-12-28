import { useEffect, useMemo, useRef } from 'react'
import { Canvas } from '@react-three/fiber'
import { Grid, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { ENGINE_BLADE_STAGES } from './engineComponents'

const BLADE_HEIGHT = 0.62

function createBladeGeometry() {
  const profile = new THREE.Shape()
  profile.moveTo(-0.28, 0)
  profile.quadraticCurveTo(0.02, 0.08, 0.24, BLADE_HEIGHT * 0.42)
  profile.quadraticCurveTo(0.3, BLADE_HEIGHT * 0.78, 0.04, BLADE_HEIGHT)
  profile.quadraticCurveTo(-0.14, BLADE_HEIGHT * 0.75, -0.28, 0)

  const geometry = new THREE.ExtrudeGeometry(profile, {
    depth: 0.055,
    bevelEnabled: false,
    steps: 1,
  })
  geometry.translate(0, 0, -0.0275)
  return geometry
}

function getHeatColor(value, minimum, maximum) {
  const normalized = maximum > minimum
    ? Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum)))
    : 0.5
  return new THREE.Color().setHSL((1 - normalized) * 0.66, 0.95, 0.5)
}

function createThermalBladeGeometry(slice) {
  const values = slice.temperature_K
  const rows = values.length
  const columns = values[0].length
  const geometry = new THREE.BufferGeometry()
  const positions = []
  const colors = []
  const indices = []

  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      const u = column / (columns - 1)
      const v = row / (rows - 1)
      const camber = 0.045 * Math.sin(Math.PI * u) * (v - 0.5)
      positions.push((u - 0.5) * 0.72, v * BLADE_HEIGHT, camber)

      const color = getHeatColor(
        values[row][column],
        slice.minimum_temperature_K,
        slice.maximum_temperature_K,
      )
      colors.push(color.r, color.g, color.b)
    }
  }

  for (let row = 0; row < rows - 1; row += 1) {
    for (let column = 0; column < columns - 1; column += 1) {
      const topLeft = row * columns + column
      const topRight = topLeft + 1
      const bottomLeft = topLeft + columns
      const bottomRight = bottomLeft + 1
      indices.push(topLeft, bottomLeft, topRight, topRight, bottomLeft, bottomRight)
    }
  }

  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

function BladeRow({ stage, selectedId, slice, wireframe, onSelect }) {
  const instancedRef = useRef()
  const bladeGeometry = useMemo(() => createBladeGeometry(), [])
  const selectedBladeSuffix = selectedId.startsWith(`${stage.id}_blade_`)
    ? Number(selectedId.slice(`${stage.id}_blade_`.length))
    : 0
  const thermalBladeIndex = Number.isInteger(selectedBladeSuffix)
    && selectedBladeSuffix >= 0
    && selectedBladeSuffix < stage.count
    ? selectedBladeSuffix
    : 0
  const thermalGeometry = useMemo(
    () => (stage.mapped && slice ? createThermalBladeGeometry(slice) : null),
    [stage.mapped, slice],
  )
  const hasProxyBlade = Boolean(thermalGeometry)
  const neutralBladeIndices = useMemo(
    () => Array.from({ length: stage.count }, (_, index) => index)
      .filter((index) => !(hasProxyBlade && index === thermalBladeIndex)),
    [hasProxyBlade, stage.count, thermalBladeIndex],
  )
  const isSelected = selectedId === stage.id || selectedId.startsWith(`${stage.id}_`)

  useEffect(() => {
    const mesh = instancedRef.current
    if (!mesh) return

    const transform = new THREE.Object3D()
    neutralBladeIndices.forEach((bladeIndex, instanceIndex) => {
      const angle = (2 * Math.PI * bladeIndex) / stage.count
      transform.position.set(
        0,
        Math.cos(angle) * stage.radius,
        Math.sin(angle) * stage.radius,
      )
      transform.rotation.set(angle, 0, 0)
      transform.updateMatrix()
      mesh.setMatrixAt(instanceIndex, transform.matrix)
    })
    mesh.instanceMatrix.needsUpdate = true
  }, [neutralBladeIndices, stage.count, stage.radius])

  return (
    <group position={[stage.x, 0, 0]}>
      <mesh
        position={[0, stage.radius * 0.55, 0]}
        onClick={(event) => {
          event.stopPropagation()
          onSelect(stage.id)
        }}
      >
        <cylinderGeometry args={[stage.radius * 0.52, stage.radius * 0.52, 0.18, 24]} />
        <meshStandardMaterial color={isSelected ? '#fbbf24' : '#94a3b8'} />
      </mesh>

      <instancedMesh
        ref={instancedRef}
        args={[bladeGeometry, undefined, neutralBladeIndices.length]}
        onClick={(event) => {
          event.stopPropagation()
          const bladeIndex = neutralBladeIndices[event.instanceId]
          onSelect(`${stage.id}_blade_${String(bladeIndex).padStart(2, '0')}`)
        }}
      >
        <meshStandardMaterial
          color={isSelected ? '#fbbf24' : '#cbd5e1'}
          metalness={0.55}
          roughness={0.38}
          wireframe={wireframe}
        />
      </instancedMesh>

      {hasProxyBlade && (
        <mesh
          geometry={thermalGeometry}
          position={[
            0,
            Math.cos((2 * Math.PI * thermalBladeIndex) / stage.count) * stage.radius,
            Math.sin((2 * Math.PI * thermalBladeIndex) / stage.count) * stage.radius,
          ]}
          rotation={[(2 * Math.PI * thermalBladeIndex) / stage.count, 0, 0]}
          onClick={(event) => {
            event.stopPropagation()
            onSelect(`${stage.id}_blade_00`)
          }}
        >
          <meshStandardMaterial
            vertexColors
            side={THREE.DoubleSide}
            metalness={0.12}
            roughness={0.5}
            wireframe={wireframe}
          />
        </mesh>
      )}
    </group>
  )
}

function EngineAssembly({
  mode,
  selectedId,
  temperatureSlice,
  casingVisible,
  onSelect,
}) {
  const wireframe = mode === 'wireframe'

  return (
    <group>
      <mesh
        position={[0, 0, 0]}
        rotation={[0, 0, Math.PI / 2]}
        onClick={() => onSelect('shaft')}
      >
        <cylinderGeometry args={[0.14, 0.14, 7.25, 32]} />
        <meshStandardMaterial color="#64748b" metalness={0.8} roughness={0.3} />
      </mesh>

      {ENGINE_BLADE_STAGES.map((stage) => (
        <BladeRow
          key={stage.id}
          stage={stage}
          selectedId={selectedId}
          slice={temperatureSlice}
          wireframe={wireframe}
          onSelect={onSelect}
        />
      ))}

      <group
        position={[-0.1, 0, 0]}
        onClick={(event) => {
          event.stopPropagation()
          onSelect('combustor')
        }}
      >
        <mesh rotation={[0, Math.PI / 2, 0]}>
          <torusGeometry args={[0.68, 0.15, 16, 64]} />
          <meshStandardMaterial color="#b45309" metalness={0.2} roughness={0.7} />
        </mesh>
        <mesh rotation={[0, Math.PI / 2, 0]}>
          <torusGeometry args={[0.38, 0.08, 12, 48]} />
          <meshStandardMaterial color="#475569" />
        </mesh>
      </group>

      {casingVisible && (
        <mesh
          rotation={[0, 0, Math.PI / 2]}
          onClick={(event) => {
            event.stopPropagation()
            onSelect('casing')
          }}
        >
          <cylinderGeometry args={[1.3, 1.3, 7.45, 64, 1, true, Math.PI * 0.18, Math.PI * 1.64]} />
          <meshStandardMaterial
            color={selectedId === 'casing' ? '#38bdf8' : '#94a3b8'}
            transparent
            opacity={wireframe ? 0.38 : 0.16}
            side={THREE.DoubleSide}
            wireframe={wireframe}
            depthWrite={false}
          />
        </mesh>
      )}
    </group>
  )
}

function CameraController({ resetSignal }) {
  const controlsRef = useRef()

  useEffect(() => {
    if (resetSignal > 0 && controlsRef.current) {
      controlsRef.current.object.position.set(8, 4.2, 7)
      controlsRef.current.target.set(0, 0, 0)
      controlsRef.current.update()
    }
  }, [resetSignal])

  return <OrbitControls ref={controlsRef} enableZoom enableRotate enablePan />
}

export default function TurbineBladeCanvas({
  mode = 'engine',
  selectedId = '',
  temperatureSlice = null,
  casingVisible = true,
  resetSignal = 0,
  onSelect = () => {},
}) {
  return (
    <div className="engine-canvas" aria-label="Illustrative procedural turbine engine scene">
      <Canvas camera={{ position: [8, 4.2, 7], fov: 42 }}>
        <color attach="background" args={['#0b1220']} />
        <ambientLight intensity={0.8} />
        <directionalLight position={[5, 8, 5]} intensity={1.3} />
        <directionalLight position={[-5, -3, -5]} intensity={0.65} />

        <EngineAssembly
          mode={mode}
          selectedId={selectedId}
          temperatureSlice={temperatureSlice}
          casingVisible={casingVisible}
          onSelect={onSelect}
        />

        <Grid
          position={[0, -1.42, 0]}
          args={[12, 7]}
          cellColor="#223047"
          sectionColor="#334155"
          fadeDistance={18}
        />
        <CameraController resetSignal={resetSignal} />
      </Canvas>
      <div className="scene-disclaimer">
        Procedural engine illustration. PINN field is a proxy on one HPT blade only.
      </div>
    </div>
  )
}

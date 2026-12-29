import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Grid, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { FIELD_MODES, THERMAL_SCALE, getThermalValue } from '../thermalData'

function getHeatColor(value) {
  const normalized = Math.max(0, Math.min(1, value))
  const color = new THREE.Color()
  color.setHSL((1 - normalized) * 0.66, 0.92, 0.52)
  return color
}

function TurbineBladeMesh({ fieldMode, currentTime, showMesh, autoRotate, onInspect }) {
  const groupRef = useRef()
  const meshRef = useRef()
  const geometry = useMemo(() => {
    const shape = new THREE.Shape()
    shape.moveTo(0, 0)
    shape.quadraticCurveTo(0.4, 0.25, 1.2, 0.08)
    shape.quadraticCurveTo(0.4, -0.08, 0, 0)

    const bladeGeometry = new THREE.ExtrudeGeometry(shape, {
      depth: 3.5,
      bevelEnabled: true,
      bevelSegments: 3,
      steps: 24,
      bevelSize: 0.02,
      bevelThickness: 0.02,
    })
    bladeGeometry.center()
    bladeGeometry.computeBoundingBox()
    return bladeGeometry
  }, [])

  useEffect(() => {
    const positions = geometry.attributes.position
    const colors = new Float32Array(positions.count * 3)
    const bounds = geometry.boundingBox
    const heightRange = bounds.max.z - bounds.min.z || 1
    const sectionRange = bounds.max.x - bounds.min.x || 1
    const scale = fieldMode === FIELD_MODES.ERROR
      ? { minimum: 0, maximum: 4.2 }
      : THERMAL_SCALE

    for (let index = 0; index < positions.count; index += 1) {
      const height = (positions.getZ(index) - bounds.min.z) / heightRange
      const section = (positions.getX(index) - bounds.min.x) / sectionRange
      const value = getThermalValue(fieldMode, currentTime, height, section)
      const normalized = (value - scale.minimum) / (scale.maximum - scale.minimum)
      const color = getHeatColor(normalized)
      colors[index * 3] = color.r
      colors[index * 3 + 1] = color.g
      colors[index * 3 + 2] = color.b
    }

    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  }, [currentTime, fieldMode, geometry])

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.24
    }
  })

  const inspectPoint = (event) => {
    event.stopPropagation()
    if (!meshRef.current) return

    const localPoint = meshRef.current.worldToLocal(event.point.clone())
    const bounds = geometry.boundingBox
    const height = (localPoint.z - bounds.min.z) / (bounds.max.z - bounds.min.z || 1)
    const section = (localPoint.x - bounds.min.x) / (bounds.max.x - bounds.min.x || 1)
    const temperature = getThermalValue(fieldMode, currentTime, height, section)
    onInspect({
      x: event.nativeEvent.clientX,
      y: event.nativeEvent.clientY,
      temperature,
      point: event.point.clone(),
      isError: fieldMode === FIELD_MODES.ERROR,
    })
  }

  return (
    <group ref={groupRef}>
      <mesh
        ref={meshRef}
        geometry={geometry}
        rotation={[Math.PI / 2, 0, 0.2]}
        onPointerMove={inspectPoint}
        onPointerOut={() => onInspect(null)}
      >
        <meshStandardMaterial
          color="#ffffff"
          vertexColors
          metalness={0.28}
          roughness={0.38}
          wireframe={showMesh}
        />
      </mesh>
    </group>
  )
}

function CameraController({ resetSignal }) {
  const controlsRef = useRef()

  useEffect(() => {
    if (resetSignal > 0 && controlsRef.current) {
      controlsRef.current.object.position.set(4, 3, 4)
      controlsRef.current.target.set(0, 0, 0)
      controlsRef.current.update()
    }
  }, [resetSignal])

  return <OrbitControls ref={controlsRef} enableZoom enableRotate enablePan />
}

function InspectionTooltip({ inspection }) {
  if (!inspection) return null

  const temperature = inspection.temperature
  const position = {
    left: inspection.x + 16,
    top: Math.max(inspection.y - 24, 12),
  }

  return (
    <div className="inspection-tooltip" style={position}>
      <div className="tooltip-heading">
        <span className="tooltip-swatch" />
        {inspection.isError ? 'Absolute error' : 'Surface temperature'}
      </div>
      <strong>
        {inspection.isError
          ? `${temperature.toFixed(1)} ΔK / ${temperature.toFixed(1)} Δ°C`
          : `${temperature.toFixed(1)} K / ${(temperature - 273.15).toFixed(1)} °C`}
      </strong>
      <span className="tooltip-coordinates">
        X {inspection.point.x.toFixed(2)} · Y {inspection.point.y.toFixed(2)} · Z {inspection.point.z.toFixed(2)}
      </span>
    </div>
  )
}

export default function TurbineBladeCanvas({
  fieldMode = FIELD_MODES.PINN,
  currentTime = 0,
  showMesh = false,
  autoRotate = false,
  resetSignal = 0,
}) {
  const wrapperRef = useRef(null)
  const [inspection, setInspection] = useState(null)
  const handleInspect = (data) => {
    if (!data) {
      setInspection(null)
      return
    }

    const bounds = wrapperRef.current?.getBoundingClientRect()
    if (!bounds) return
    setInspection({
      ...data,
      x: Math.max(8, Math.min(data.x - bounds.left, bounds.width - 210)),
      y: Math.max(12, Math.min(data.y - bounds.top - 24, bounds.height - 100)),
    })
  }

  return (
    <div className="canvas-shell" ref={wrapperRef}>
      <Canvas camera={{ position: [4, 3, 4], fov: 50 }} dpr={[1, 1.75]}>
        <color attach="background" args={['#0b111a']} />
        <ambientLight intensity={0.72} />
        <directionalLight position={[5, 8, 5]} intensity={1.35} />
        <directionalLight position={[-5, -3, -5]} intensity={0.48} />

        <TurbineBladeMesh
          fieldMode={fieldMode}
          currentTime={currentTime}
          showMesh={showMesh}
          autoRotate={autoRotate}
          onInspect={handleInspect}
        />

        <Grid
          infiniteGrid
          fadeDistance={20}
          sectionColor="#294155"
          cellColor="#182936"
          position={[0, -1.9, 0]}
        />
        <CameraController resetSignal={resetSignal} />
      </Canvas>
      <InspectionTooltip inspection={inspection} />
    </div>
  )
}

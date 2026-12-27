import { useEffect, useMemo, useRef } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Grid } from '@react-three/drei'
import * as THREE from 'three'

function getHeatColor(t) {
  const clamped = Math.max(0, Math.min(1, t))
  const color = new THREE.Color()
  color.setHSL((1 - clamped) * 0.66, 1.0, 0.5)
  return color
}

function TurbineBladeMesh({ meshView, gridData }) {
  const geometry = useMemo(() => {
    const shape = new THREE.Shape()
    shape.moveTo(0, 0)
    shape.quadraticCurveTo(0.4, 0.25, 1.2, 0.08)
    shape.quadraticCurveTo(0.4, -0.08, 0, 0)

    const extrudeSettings = {
      depth: 3.5,
      bevelEnabled: true,
      bevelSegments: 3,
      steps: 24,
      bevelSize: 0.02,
      bevelThickness: 0.02,
    }

    const geo = new THREE.ExtrudeGeometry(shape, extrudeSettings)
    geo.center()

    const pos = geo.attributes.position
    const count = pos.count
    const colors = new Float32Array(count * 3)

    const temps = Array.isArray(gridData?.temperature) ? gridData.temperature : []
    const hasTemps = temps.length > 0
    const minT = hasTemps ? Math.min(...temps) : 300
    const maxT = hasTemps ? Math.max(...temps) : 340
    const range = maxT - minT || 1

    geo.computeBoundingBox()
    const minZ = geo.boundingBox.min.z
    const maxZ = geo.boundingBox.max.z
    const zRange = maxZ - minZ || 1

    for (let i = 0; i < count; i++) {
      const z = pos.getZ(i)
      const normPos = (z - minZ) / zRange
      let tNorm = normPos

      if (hasTemps) {
        const idx = Math.min(temps.length - 1, Math.floor(normPos * (temps.length - 1)))
        tNorm = (temps[idx] - minT) / range
      }

      const c = getHeatColor(tNorm)
      colors[i * 3] = c.r
      colors[i * 3 + 1] = c.g
      colors[i * 3 + 2] = c.b
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    return geo
  }, [gridData])

  const useVertexColors = meshView === 'heatmap'
  const meshColor =
    meshView === 'stress'
      ? '#f97316'
      : meshView === 'wireframe'
      ? '#22d3ee'
      : '#ffffff'

  return (
    <mesh geometry={geometry} rotation={[Math.PI / 2, 0, 0.2]}>
      <meshStandardMaterial
        color={meshColor}
        vertexColors={useVertexColors}
        metalness={useVertexColors ? 0.2 : 0.6}
        roughness={useVertexColors ? 0.4 : 0.3}
        wireframe={meshView === 'wireframe'}
      />
    </mesh>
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

export default function TurbineBladeCanvas({ meshView = 'heatmap', gridData = null, resetSignal = 0 }) {
  return (
    <div style={{ width: '100%', height: '500px', borderRadius: '12px', overflow: 'hidden', background: '#0f172a' }}>
      <Canvas camera={{ position: [4, 3, 4], fov: 50 }}>
        <ambientLight intensity={0.7} />
        <directionalLight position={[5, 8, 5]} intensity={1.2} />
        <directionalLight position={[-5, -3, -5]} intensity={0.5} />

        <TurbineBladeMesh meshView={meshView} gridData={gridData} />

        <Grid infiniteGrid fadeDistance={20} sectionColor="#334155" cellColor="#1e293b" />
        <CameraController resetSignal={resetSignal} />
      </Canvas>
    </div>
  )
}

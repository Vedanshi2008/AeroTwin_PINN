import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Grid } from '@react-three/drei'
import * as THREE from 'three'

function TurbineBladeMesh({ meshView }) {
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
    return geo
  }, [])

  const meshColor =
    meshView === 'stress'
      ? '#f97316'
      : meshView === 'wireframe'
      ? '#22d3ee'
      : '#38bdf8'

  return (
    <mesh geometry={geometry} rotation={[Math.PI / 2, 0, 0.2]}>
      <meshStandardMaterial
        color={meshColor}
        metalness={0.6}
        roughness={0.3}
        wireframe={meshView === 'wireframe'}
      />
    </mesh>
  )
}

export default function TurbineBladeCanvas({ meshView = 'heatmap' }) {
  return (
    <div style={{ width: '100%', height: '500px', borderRadius: '12px', overflow: 'hidden', background: '#0f172a' }}>
      <Canvas camera={{ position: [4, 3, 4], fov: 50 }}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[5, 8, 5]} intensity={1.2} />
        <directionalLight position={[-5, -3, -5]} intensity={0.4} />

        <TurbineBladeMesh meshView={meshView} />

        <Grid infiniteGrid fadeDistance={20} sectionColor="#334155" cellColor="#1e293b" />
        <OrbitControls enableZoom={true} enableRotate={true} enablePan={true} />
      </Canvas>
    </div>
  )
}

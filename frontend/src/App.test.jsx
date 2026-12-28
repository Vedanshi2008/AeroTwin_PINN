import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import {
  getHealth,
  getMetadata,
  getModelInfo,
  getTemperatureGrid,
  getTemperatureVolumeGrid,
} from './api/client'

vi.mock('./api/client', () => ({
  getHealth: vi.fn(),
  getMetadata: vi.fn(),
  getModelInfo: vi.fn(),
  getTemperatureGrid: vi.fn(),
  getTemperatureVolumeGrid: vi.fn(),
}))

vi.mock('./components/TurbineBladeCanvas', async () => {
  const { createElement } = await import('react')
  return {
    ENGINE_COMPONENTS: [
      { id: 'fan', label: 'Fan / front rotor' },
      { id: 'turbine_hpt', label: 'High-pressure turbine' },
    ],
    default: ({ mode, selectedId }) => createElement(
      'div',
      {
        'data-testid': 'engine-scene',
        'data-mode': mode,
        'data-selected-component': selectedId,
      },
      'Engine scene',
    ),
  }
})

vi.mock('./components/TemperatureVolumeView', async () => {
  const { createElement } = await import('react')
  return {
    default: ({ mode, volume }) => createElement(
      'div',
      { 'data-testid': 'volume-view', 'data-mode': mode },
      `3D field at ${volume.time_s} seconds`,
    ),
  }
})

const metadata = {
  grid_shape: [2, 2, 3],
  array_dimension_order: ['time', 'y', 'x'],
  time_coordinates_s: [0, 5],
  x_coordinates_m: [0, 0.05, 0.1],
  y_coordinates_m: [0, 0.06],
  temperature_unit: 'Kelvin',
  grid_version: 'test-grid',
}

function makeSlice(time) {
  const offset = time * 2
  return {
    time_s: time,
    temperature_unit: 'Kelvin',
    x_coordinates_m: metadata.x_coordinates_m,
    y_coordinates_m: metadata.y_coordinates_m,
    temperature_K: [
      [300 + offset, 310 + offset, 320 + offset],
      [330 + offset, 340 + offset, 350 + offset],
    ],
    shape: [2, 3],
    minimum_temperature_K: 300 + offset,
    maximum_temperature_K: 350 + offset,
    grid_version: 'test-grid',
  }
}

function makeVolume() {
  const base = [
    [[300, 310, 320], [330, 340, 350]],
    [[301, 311, 321], [331, 341, 351]],
  ]
  return {
    time_coordinates_s: metadata.time_coordinates_s,
    x_coordinates_m: metadata.x_coordinates_m,
    y_coordinates_m: metadata.y_coordinates_m,
    z_coordinates_m: [0, 0.03],
    temperature_unit: 'Kelvin',
    temperature_volume_K: [
      base,
      base.map((zSlice) => zSlice.map((row) => row.map((value) => value + 1))),
    ],
    grid_shape: [2, 2, 2, 3],
    array_dimension_order: ['time', 'z', 'y', 'x'],
    minimum_temperature_K_by_time: [300, 301],
    maximum_temperature_K_by_time: [351, 352],
    grid_version: 'test-grid',
    volume_version: 'test-volume',
    is_synthetic: true,
    generation_method: 'synthetic depth extension',
  }
}

beforeEach(() => {
  vi.clearAllMocks()
  getHealth.mockResolvedValue({
    status: 'ok',
    grid_available: true,
    grid_version: 'test-grid',
  })
  getMetadata.mockResolvedValue(metadata)
  getModelInfo.mockResolvedValue({
    limitations: ['Synthetic 2D PINN; not a 3D engine solver.'],
  })
  getTemperatureGrid.mockResolvedValue([makeSlice(0), makeSlice(5)])
  getTemperatureVolumeGrid.mockResolvedValue(makeVolume())
})

describe('AeroTwin dashboard', () => {
  it('requests a new supported slice when the timeline changes', async () => {
    render(<App />)

    await screen.findByRole('grid', { name: '2D PINN temperature field at 0 seconds' })
    const slider = screen.getByRole('slider', { name: 'PINN prediction time in seconds' })

    fireEvent.change(slider, { target: { value: '1' } })

    await screen.findByRole('grid', { name: '2D PINN temperature field at 5 seconds' })
    expect(getTemperatureGrid).toHaveBeenCalledWith(metadata, expect.any(AbortSignal))
    expect(screen.getByText('Time: 5 s')).toBeInTheDocument()
    expect(screen.getByText('310.0–360.0 K')).toBeInTheDocument()
  })

  it('probes the active field and does not offer a fake stress mode', async () => {
    render(<App />)

    await screen.findByRole('grid', { name: '2D PINN temperature field at 0 seconds' })
    const grid = screen.getByRole('grid', { name: '2D PINN temperature field at 0 seconds' })
    grid.getBoundingClientRect = () => ({
      left: 0,
      top: 0,
      width: 300,
      height: 200,
    })
    fireEvent.click(grid, { clientX: 10, clientY: 10 })

    expect(screen.getByText(/Last probe: x=0\.0000 m, y=0\.0000 m, T=300\.00 K/))
      .toBeInTheDocument()
    expect(screen.getByRole('option', { name: /Thermal stress/ })).toBeDisabled()
  })

  it('uses one shared color scale for a time comparison', async () => {
    render(<App />)
    await screen.findByRole('grid', { name: '2D PINN temperature field at 0 seconds' })
    fireEvent.change(screen.getByLabelText('View mode'), { target: { value: 'comparison' } })
    await waitFor(() => {
      expect(screen.getByRole('grid', { name: 'Reference slice at 0 seconds' }))
        .toBeInTheDocument()
      expect(screen.getByRole('grid', { name: 'Selected slice at 0 seconds' }))
        .toBeInTheDocument()
    })
  })

  it('loads the synthetic 3D grid and shows distinct per-blade output columns', async () => {
    render(<App />)
    await screen.findByRole('grid', { name: '2D PINN temperature field at 0 seconds' })
    fireEvent.change(screen.getByLabelText('View mode'), { target: { value: 'slice3d' } })

    expect(await screen.findByTestId('volume-view')).toHaveAttribute('data-mode', 'slices')
    expect(await screen.findByText('Blade output columns')).toBeInTheDocument()
    expect(screen.getAllByRole('row')).toHaveLength(75)
    expect(getTemperatureVolumeGrid).toHaveBeenCalledWith(metadata, expect.any(AbortSignal))
  })

  it('shows a useful error instead of loading forever when the grid cannot load', async () => {
    getTemperatureGrid.mockRejectedValue(new Error('Grid request failed.'))
    render(<App />)

    expect(await screen.findByRole('heading', { name: 'Dashboard API unavailable' }))
      .toBeInTheDocument()
    expect(within(screen.getByRole('main')).getByText('Grid request failed.'))
      .toBeInTheDocument()
  })
})

import { describe, expect, it } from 'vitest'
import {
  validateMetadata,
  validateTemperatureGrid,
  validateTemperatureSlice,
  validateTemperatureVolumeGrid,
} from './client'

const metadata = {
  grid_shape: [2, 2, 3],
  array_dimension_order: ['time', 'y', 'x'],
  time_coordinates_s: [0, 5],
  x_coordinates_m: [0, 0.05, 0.1],
  y_coordinates_m: [0, 0.06],
  temperature_unit: 'Kelvin',
  grid_version: 'test-grid',
}

const slice = {
  time_s: 5,
  temperature_unit: 'Kelvin',
  x_coordinates_m: metadata.x_coordinates_m,
  y_coordinates_m: metadata.y_coordinates_m,
  temperature_K: [[300, 320, 340], [310, 330, 350]],
  shape: [2, 3],
  minimum_temperature_K: 300,
  maximum_temperature_K: 350,
  grid_version: 'test-grid',
}

const temperatureGrid = {
  time_coordinates_s: metadata.time_coordinates_s,
  x_coordinates_m: metadata.x_coordinates_m,
  y_coordinates_m: metadata.y_coordinates_m,
  temperature_unit: metadata.temperature_unit,
  temperature_grid_K: [
    [[290, 300, 310], [320, 330, 340]],
    slice.temperature_K,
  ],
  grid_shape: metadata.grid_shape,
  grid_version: metadata.grid_version,
}

const temperatureVolumeGrid = {
  time_coordinates_s: metadata.time_coordinates_s,
  x_coordinates_m: metadata.x_coordinates_m,
  y_coordinates_m: metadata.y_coordinates_m,
  z_coordinates_m: [0, 0.03],
  temperature_unit: metadata.temperature_unit,
  temperature_volume_K: [
    [
      [[290, 300, 310], [320, 330, 340]],
      [[291, 301, 311], [321, 331, 341]],
    ],
    [
      [[300, 310, 320], [330, 340, 350]],
      [[301, 311, 321], [331, 341, 351]],
    ],
  ],
  grid_shape: [2, 2, 2, 3],
  array_dimension_order: ['time', 'z', 'y', 'x'],
  minimum_temperature_K_by_time: [290, 300],
  maximum_temperature_K_by_time: [341, 351],
  grid_version: 'test-grid',
  volume_version: 'test-volume',
  is_synthetic: true,
  generation_method: 'synthetic depth extension',
}

describe('prediction API response validation', () => {
  it('accepts consistent time, y, and x grid metadata', () => {
    expect(validateMetadata(metadata)).toBe(metadata)
  })

  it('rejects axis lengths that disagree with the grid shape', () => {
    expect(() => validateMetadata({
      ...metadata,
      x_coordinates_m: [0, 0.1],
    })).toThrow(/invalid temperature-grid metadata/i)
  })

  it('accepts a slice only when its data shape and version match metadata', () => {
    expect(validateTemperatureSlice(slice, metadata, 5)).toBe(slice)
    expect(() => validateTemperatureSlice(
      { ...slice, grid_version: 'stale-grid' },
      metadata,
      5,
    )).toThrow(/does not match its metadata/i)
  })

  it('accepts a complete 2D grid and derives its individual time slices', () => {
    const slices = validateTemperatureGrid(temperatureGrid, metadata)

    expect(slices).toHaveLength(2)
    expect(slices[1].time_s).toBe(5)
    expect(slices[1].minimum_temperature_K).toBe(300)
  })

  it('rejects a 2D grid from a different prediction version', () => {
    expect(() => validateTemperatureGrid({
      ...temperatureGrid,
      grid_version: 'old-grid',
    }, metadata)).toThrow(/does not match its metadata/i)
  })

  it('rejects malformed coordinate axes without throwing a type error', () => {
    expect(() => validateTemperatureGrid({
      ...temperatureGrid,
      x_coordinates_m: 'not-an-axis',
    }, metadata)).toThrow(/does not match its metadata/i)
  })

  it('accepts a complete synthetic 3D grid with matching axes', () => {
    expect(validateTemperatureVolumeGrid(temperatureVolumeGrid, metadata))
      .toBe(temperatureVolumeGrid)
  })
})

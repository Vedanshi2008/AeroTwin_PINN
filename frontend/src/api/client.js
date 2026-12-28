const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

async function requestJson(path, signal) {
  const response = await fetch(`${API_BASE}${path}`, { signal })
  let data

  try {
    data = await response.json()
  } catch {
    throw new Error(`The API returned invalid JSON for ${path}.`)
  }

  if (!response.ok) {
    throw new Error(data?.detail || `API request failed with HTTP ${response.status}.`)
  }

  return data
}

export function validateMetadata(metadata) {
  const shape = metadata?.grid_shape
  const times = metadata?.time_coordinates_s
  const x = metadata?.x_coordinates_m
  const y = metadata?.y_coordinates_m

  if (
    !Array.isArray(shape)
    || shape.length !== 3
    || !shape.every((size) => Number.isInteger(size) && size > 0)
    || metadata.array_dimension_order?.join(',') !== 'time,y,x'
    || !Array.isArray(times)
    || !Array.isArray(x)
    || !Array.isArray(y)
    || shape[0] !== times.length
    || shape[1] !== y.length
    || shape[2] !== x.length
    || ![times, x, y].every((axis) => axis.every(Number.isFinite))
    || !times.every((time, index) => index === 0 || time > times[index - 1])
    || metadata.temperature_unit !== 'Kelvin'
    || typeof metadata.grid_version !== 'string'
  ) {
    throw new Error('The API returned invalid temperature-grid metadata.')
  }

  return metadata
}

export function validateTemperatureSlice(slice, metadata, requestedTime) {
  const { grid_shape: [, rows, columns] } = metadata
  const values = slice?.temperature_K

  if (
    !Array.isArray(values)
    || values.length !== rows
    || !values.every(
      (row) => Array.isArray(row)
        && row.length === columns
        && row.every(Number.isFinite),
    )
    || slice.shape?.[0] !== rows
    || slice.shape?.[1] !== columns
    || !Array.isArray(slice.x_coordinates_m)
    || slice.x_coordinates_m.length !== columns
    || !Array.isArray(slice.y_coordinates_m)
    || slice.y_coordinates_m.length !== rows
    || !Number.isFinite(slice.time_s)
    || slice.temperature_unit !== metadata.temperature_unit
    || slice.grid_version !== metadata.grid_version
    || Math.abs(slice.time_s - requestedTime) > 1e-6
    || !Number.isFinite(slice.minimum_temperature_K)
    || !Number.isFinite(slice.maximum_temperature_K)
  ) {
    throw new Error('The API returned a temperature slice that does not match its metadata.')
  }

  return slice
}

function matchesAxis(values, expected) {
  return Array.isArray(values)
    && values.length === expected.length
    && values.every((value, index) => Number.isFinite(value) && value === expected[index])
}

export function validateTemperatureGrid(grid, metadata) {
  const [timeCount, rows, columns] = metadata.grid_shape
  const values = grid?.temperature_grid_K

  if (
    !Array.isArray(values)
    || values.length !== timeCount
    || !values.every(
      (timeSlice) => Array.isArray(timeSlice)
        && timeSlice.length === rows
        && timeSlice.every(
          (row) => Array.isArray(row)
            && row.length === columns
            && row.every(Number.isFinite),
        ),
    )
    || !matchesAxis(grid.grid_shape, metadata.grid_shape)
    || grid.grid_version !== metadata.grid_version
    || grid.temperature_unit !== metadata.temperature_unit
    || !matchesAxis(grid.time_coordinates_s, metadata.time_coordinates_s)
    || !matchesAxis(grid.x_coordinates_m, metadata.x_coordinates_m)
    || !matchesAxis(grid.y_coordinates_m, metadata.y_coordinates_m)
  ) {
    throw new Error('The API returned a temperature grid that does not match its metadata.')
  }

  return values.map((temperature_K, timeIndex) => {
    const temperatures = temperature_K.flat()
    return {
      time_s: metadata.time_coordinates_s[timeIndex],
      temperature_unit: metadata.temperature_unit,
      x_coordinates_m: metadata.x_coordinates_m,
      y_coordinates_m: metadata.y_coordinates_m,
      temperature_K,
      shape: [rows, columns],
      minimum_temperature_K: Math.min(...temperatures),
      maximum_temperature_K: Math.max(...temperatures),
      grid_version: metadata.grid_version,
    }
  })
}

export function validateTemperatureVolumeGrid(volume, metadata) {
  const [timeCount, rows, columns] = metadata.grid_shape
  const shape = volume?.grid_shape
  const values = volume?.temperature_volume_K

  if (
    !Array.isArray(shape)
    || shape.length !== 4
    || shape[0] !== timeCount
    || shape[1] !== volume.z_coordinates_m?.length
    || shape[2] !== rows
    || shape[3] !== columns
    || volume.array_dimension_order?.join(',') !== 'time,z,y,x'
    || !Array.isArray(values)
    || values.length !== timeCount
    || !values.every(
      (timeVolume) => Array.isArray(timeVolume)
        && timeVolume.length === shape[1]
        && timeVolume.every(
          (zSlice) => Array.isArray(zSlice)
            && zSlice.length === rows
            && zSlice.every(
              (row) => Array.isArray(row)
                && row.length === columns
                && row.every(Number.isFinite),
            ),
        ),
    )
    || volume.grid_version !== metadata.grid_version
    || volume.temperature_unit !== metadata.temperature_unit
    || typeof volume.volume_version !== 'string'
    || !Array.isArray(volume.z_coordinates_m)
    || !volume.z_coordinates_m.every(Number.isFinite)
    || !matchesAxis(volume.time_coordinates_s, metadata.time_coordinates_s)
    || !matchesAxis(volume.x_coordinates_m, metadata.x_coordinates_m)
    || !matchesAxis(volume.y_coordinates_m, metadata.y_coordinates_m)
    || !Array.isArray(volume.minimum_temperature_K_by_time)
    || volume.minimum_temperature_K_by_time.length !== timeCount
    || !volume.minimum_temperature_K_by_time.every(Number.isFinite)
    || !Array.isArray(volume.maximum_temperature_K_by_time)
    || volume.maximum_temperature_K_by_time.length !== timeCount
    || !volume.maximum_temperature_K_by_time.every(Number.isFinite)
    || volume.is_synthetic !== true
    || typeof volume.generation_method !== 'string'
  ) {
    throw new Error('The API returned a 3D temperature grid that does not match its metadata.')
  }

  return volume
}

export async function getHealth(signal) {
  return requestJson('/api/health', signal)
}

export async function getMetadata(signal) {
  return validateMetadata(await requestJson('/api/metadata', signal))
}

export async function getModelInfo(signal) {
  return requestJson('/api/model-info', signal)
}

export async function getTemperatureSlice(time, metadata, signal) {
  const query = new URLSearchParams({ time_s: String(time) })
  const slice = await requestJson(`/api/temperature?${query}`, signal)
  return validateTemperatureSlice(slice, metadata, time)
}

export async function getTemperatureGrid(metadata, signal) {
  const grid = await requestJson('/api/temperature-grid', signal)
  return validateTemperatureGrid(grid, metadata)
}

export async function getTemperatureVolumeGrid(metadata, signal) {
  const grid = await requestJson('/api/temperature-volume-grid', signal)
  return validateTemperatureVolumeGrid(grid, metadata)
}

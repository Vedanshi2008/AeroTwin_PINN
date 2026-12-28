export const ENGINE_BLADE_STAGES = [
  { id: 'fan', label: 'Fan', x: -3.1, radius: 0.56, count: 18 },
  { id: 'compressor_lpc', label: 'Low-pressure compressor', x: -2.05, radius: 0.48, count: 16 },
  { id: 'compressor_hpc', label: 'High-pressure compressor', x: -1.15, radius: 0.42, count: 14 },
  { id: 'turbine_hpt', label: 'High-pressure turbine', x: 0.9, radius: 0.43, count: 12, mapped: true },
  { id: 'turbine_lpt', label: 'Low-pressure turbine', x: 1.95, radius: 0.47, count: 14 },
]

export const ENGINE_COMPONENTS = [
  { id: 'fan', label: 'Fan / front rotor' },
  { id: 'compressor_lpc', label: 'Low-pressure compressor' },
  { id: 'compressor_hpc', label: 'High-pressure compressor' },
  { id: 'combustor', label: 'Combustor' },
  { id: 'turbine_hpt', label: 'High-pressure turbine' },
  { id: 'turbine_lpt', label: 'Low-pressure turbine' },
  { id: 'shaft', label: 'Shaft and hub' },
]

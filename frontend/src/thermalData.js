export const FIELD_MODES = Object.freeze({
  PINN: 'pinn',
  REFERENCE: 'reference',
  ERROR: 'error',
})

export const THERMAL_SCALE = Object.freeze({
  minimum: 300,
  maximum: 340.2,
})

export const ERROR_SCALE = Object.freeze({
  minimum: 0,
  maximum: 4.2,
})

const SLICE_COUNT = 30
const clamp = (value, minimum, maximum) => Math.max(minimum, Math.min(maximum, value))

const PINN_FIELD = Array.from({ length: SLICE_COUNT }, (_, index) => {
  const height = index / (SLICE_COUNT - 1)
  return 300 + 29.2 * height + 1.4 * Math.sin(Math.PI * height)
})

const REFERENCE_FIELD = PINN_FIELD.map((temperature, index) =>
  clamp(temperature + 1.2 * Math.sin(index * 0.53) - 0.35, THERMAL_SCALE.minimum, THERMAL_SCALE.maximum),
)

function sampleField(field, height) {
  const samplePosition = clamp(height, 0, 1) * (field.length - 1)
  const lowerIndex = Math.floor(samplePosition)
  const upperIndex = Math.min(field.length - 1, lowerIndex + 1)
  const fraction = samplePosition - lowerIndex
  return field[lowerIndex] * (1 - fraction) + field[upperIndex] * fraction
}

export function getThermalValue(mode, time, height, crossSection = 0.5) {
  const normalizedHeight = clamp(height, 0, 1)
  const normalizedSection = clamp(crossSection, 0, 1)
  const heating = (clamp(time, 0, 10) / 10) * (10.4 * normalizedHeight + 0.6 * normalizedSection)
  const prediction = clamp(
    sampleField(PINN_FIELD, normalizedHeight) + heating,
    THERMAL_SCALE.minimum,
    THERMAL_SCALE.maximum,
  )
  const reference = clamp(
    sampleField(REFERENCE_FIELD, normalizedHeight) + heating * 0.88,
    THERMAL_SCALE.minimum,
    THERMAL_SCALE.maximum,
  )

  if (mode === FIELD_MODES.ERROR) {
    return clamp(Math.abs(prediction - reference), ERROR_SCALE.minimum, ERROR_SCALE.maximum)
  }

  return mode === FIELD_MODES.REFERENCE ? reference : prediction
}

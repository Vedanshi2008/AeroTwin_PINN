# AeroTwin Backend API

Run the unified FastAPI application from the repository root:

```powershell
python -m uvicorn backend.main:app --reload
```

The API reads dashboard artifacts from `backend/data/generated/` and the
time-dependent PINN grid from `results/temperature_grid/`. Generate the latter
with `python -m backend.export_temperature_grid` if it is missing.

## Endpoints

| Method | Path | Query parameters | Response |
| --- | --- | --- | --- |
| `GET` | `/health` | None | Backend readiness, prediction-grid availability, and grid version |
| `GET` | `/api/health` | None | Prediction-grid health |
| `GET` | `/predict/point` | `x_m` (0-0.1), `y_m` (0-0.06), `time_s` (0-10) | One cached-checkpoint temperature prediction in Kelvin |
| `GET` | `/api/predict/point` | `x_m`, `y_m`, `time_s` | Alias for `/predict/point` |
| `GET` | `/api/metadata` | None | Grid dimensions, axis order, coordinates, time samples, units, and version |
| `GET` | `/api/temperature` | `time_s` (supported saved time) | One `[y, x]` temperature slice and its coordinates, units, range, and version |
| `GET` | `/api/temperature-grid` | None | All saved 2D time slices, used for smooth local playback |
| `GET` | `/api/temperature-volume-grid` | None | Generated synthetic `[time, z, y, x]` volume for 3D views |
| `GET` | `/api/model-info` | None | Model scope, checkpoint provenance, validation metrics, and limitations |
| `GET` | `/api/coordinates` | `offset` (>= 0), `limit` (1-10000) | Coordinate grid object |
| `GET` | `/api/coordinate-grid` | `offset`, `limit` | Coordinate grid alias |
| `GET` | `/coordinate_grid.json` | `offset`, `limit` | Coordinate grid alias |
| `GET` | `/api/temperatures` | `offset`, `limit` | Static dashboard temperatures |
| `GET` | `/api/temperature-data` | `offset`, `limit` | Static temperature alias |
| `GET` | `/api/grid-data` | `offset`, `limit` | Static dashboard coordinate and temperature data |
| `GET` | `/mesh` | `grid_size` (2-100) | Generated regular point-grid preview; not a turbine surface mesh |

## PINN grid contract

The exported NumPy array is ordered `[time, y, x]` and currently has shape
`[21, 31, 51]`. `/api/temperature?time_s=5` returns a two-dimensional field
with shape `[31, 51]`, plus `x_coordinates_m`, `y_coordinates_m`, the actual
served time, temperature unit, min/max, and `grid_version`.

Only times listed in `/api/metadata` are supported. The current saved grid
contains 21 evenly spaced times from 0 through 10 seconds. Unsupported times return HTTP 400;
invalid query values return HTTP 422; unavailable or invalid grid artifacts
return HTTP 503.

`grid_version` is a SHA-256 digest prefix of the loaded prediction array. The
single-slice endpoint returns one complete, versioned result. Clients that call
it during interactive playback should apply the field, legend, time, and
telemetry together and ignore stale responses.

`/api/temperature-grid` returns the complete saved `[time, y, x]` grid in one
response. The frontend validates it against `/api/metadata` and uses the
in-memory slices during playback instead of requesting and rebuilding the
large heatmap for every timestep.

`/api/temperature-volume-grid` returns shape `[21, 17, 31, 51]`, ordered
`[time, z, y, x]`. It extends the saved 2D field with a decaying sinusoidal
depth mode over `z = 0..0.03 m`; the mode is zero at both depth boundaries.
The depth-mode amplitude is 15 K and its decay uses the benchmark diffusivity,
`5e-6 m^2/s`; these parameters are returned with the response.
This deterministic volume is a **synthetic visualization dataset**, not a
trained 3D PINN, measured data, or a validated engine solution. Its response
includes the base grid version, generated volume version, axis coordinates,
per-time ranges, and generation-method disclosure.

## Model scope

`/api/model-info` identifies the current model as a synthetic 2D thermal PINN
with inputs `(x, y, t)`. It is not a 3D engine solver. The engine geometry and
any surface mapping are illustrative until independently defined and validated.
Thermal stress is not calculated.

The point prediction route loads the best checkpoint once (falling back to the
standard Day 2 checkpoint when needed) and reuses the model for later requests.
Its coordinates must be within the trained model's input domain.

## Response errors

- Unknown query parameters: `400 {"detail":"Unknown query parameters","parameters":[...]}`
- Unsupported saved time: `400` with the available time coordinates
- Invalid or out-of-range query parameters: `422`
- Missing or invalid prediction grid: `503`
- Missing or invalid static dashboard grid: `404`

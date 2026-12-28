# AeroTwin PINN: Project Guide and Analysis

**Reviewed:** 27 December 2026
**Scope:** Current merged workspace, including the Python backend, React dashboard, saved datasets, model artifacts, generated results, and tests.

## Executive summary

AeroTwin is a research prototype for predicting temperature in a **synthetic, two-dimensional, time-dependent heat-transfer problem** using a Physics-Informed Neural Network (PINN). The Python backend loads synthetic measurements and physics constraints, trains or evaluates a PyTorch model, and exports prediction grids. A React/Three.js dashboard displays a turbine-blade-like 3D visualization.

The repository has useful foundations—input validation, PDE and boundary-condition code, saved checkpoints, analytical comparisons, temperature-grid export, and automated tests. The dashboard loads saved PINN slices for local playback, and has 2D and synthetic 3D field views plus per-blade proxy output columns. It remains a 2D trained model with illustrative geometry; the generated 3D volume is not a trained engine solver, and thermal stress remains unavailable.

The project should therefore be presented as a **synthetic 2D thermal PINN prototype with a 3D visualization concept**, not as a validated 3D aerospace digital twin.

## 1. Purpose and current scientific scope

The intended purpose is to explore whether a neural network can predict temperature while respecting a heat-equation model, then make those predictions easier to inspect through visualizations.

The trained model uses inputs `(x, y, t)` and predicts temperature in kelvin. Its synthetic benchmark domain is:

- `x`: 0 to 0.1 metres
- `y`: 0 to 0.06 metres
- `t`: 0 to 10 seconds
- Thermal diffusivity: `5e-6 m^2/s`

The governing equation used by the residual is:

`T_t = alpha * (T_xx + T_yy)`

This is a 2D heat-transfer model. The repository also contains turbine geometry utilities and a 3D viewer, but the current PINN does not solve a 3D blade heat equation or a coupled structural stress problem.

## 2. How the project works

### Data and model training

`backend/data/dataset_loader.py` reads `data/AeroTwin_Synthetic_PINN_Dataset.zip`. It loads sensor measurements, boundary conditions, collocation points, initial conditions, and reference temperatures. It checks required columns, numeric values, finite values, domain bounds, and train/test splits before returning tensors.

The default `ThermalPINN` in `backend/models/pinn_model.py` is a fully connected network with layer sizes `[3, 64, 64, 64, 1]`. It scales the physical coordinates and maps its normalized output back to kelvin. `backend/physics/pde_residual.py` calculates the PDE residual with PyTorch autograd. `backend/physics/boundary_conditions.py` provides Dirichlet and Neumann losses; the current trainer uses sensor, PDE, Dirichlet-boundary, and initial-condition losses.

`backend/train.py` trains with Adam, weights sensor errors using measurement standard deviations, validates dataset tensor shapes, supports checkpoints, and writes training history and a loss plot. The current saved model is described as a 1,000-epoch checkpoint.

### Validation and output generation

- `backend/validate_day3.py` compares the PINN with an analytical reference and calculates PDE-residual metrics.
- `backend/export_temperature_grid.py` evaluates a checkpoint on a regular grid and writes a NumPy array plus JSON metadata under `results/temperature_grid/`.
- `backend/visualize_results.py` writes offline contour plots at selected times and prediction-comparison plots under `results/visualizations/`.
- `backend/data/meshing.py` contains coordinate validation, parametric blade generation, OBJ/STL loading, and coordinate-grid export utilities.

The saved prediction grid has shape **`[11, 31, 51]`**, ordered as `[time, y, x]`, for 11 times from 0 to 10 seconds. It contains 17,391 predictions.

### Dashboard

`frontend/src/App.jsx` loads health, metadata, model information, and the selected time slice through `frontend/src/api/client.js`. `frontend/src/components/TurbineBladeCanvas.jsx` renders an illustrative multi-stage engine with React Three Fiber and Three.js. The dashboard includes supported-time playback, component selection, a casing toggle, wireframe, 2D field, time comparison, midspan profile, temperature probes, and a legend.

The assembly is procedural demonstrator geometry, not an imported CAD asset. The thermal field is visibly identified as a proxy on one HPT blade; it is not evidence of a validated engine-surface mapping.

## 3. What the dashboard currently shows

The dashboard obtains its canonical prediction grid through `/api/metadata` and `/api/temperature`. The grid has 11 integer-second samples from 0 through 10 seconds, each a 31-by-51 temperature field in kelvin.

### Time control

The slider uses the supported integer-second samples. The dashboard loads the complete saved 2D grid once and changes time locally, so playback does not request a new slice or rebuild thousands of individual cell elements every step. Play/pause and speed controls step through the saved samples. Half-second interpolation is not implemented.

### Visualization modes

| Mode | Current behavior | Scope |
| --- | --- | --- |
| **Engine + thermal proxy** | Shows the procedural engine and maps the active 2D slice across one HPT proxy blade; other components remain neutral. | Illustrative coordinate scaling only; not validated against CAD or a 3D thermal solution. |
| **Engine wireframe** | Shows the procedural assembly as a wireframe and keeps the selected 2D field available alongside it. | Geometry visualization, not a CFD/FEM mesh. |
| **2D temperature field** | Shows the active `[y, x]` slice as an interactive grid; selecting a cell reports its coordinates, time, and temperature. | Values come from the saved PINN grid. |
| **3D temperature surface** | Displays temperature as a 3D surface at the middle depth of a generated volume. | The volume is a synthetic extension of the 2D PINN field, not a trained 3D prediction. |
| **3D orthogonal slices** | Displays center x–y, x–z, and y–z planes from the generated volume. | This is a synthetic visualization dataset, not an engine measurement or validated 3D solution. |
| **Per-blade output table** | Lists proxy temperatures and sample coordinates for each procedural rotor blade, with separate 2D and synthetic 3D columns. | Blade locations are illustratively mapped into the synthetic field; values are not blade-specific engineering predictions. |
| **Compare with t = 0** | Displays the baseline and selected time slices with one shared color scale. | Both fields use the same saved grid and coordinates. |
| **Midspan profile** | Plots temperature along x through the center y row for the selected time. | A cross-section of the 2D field, not an engine-wide profile. |
| **Thermal stress** | Disabled and labelled as not calculated. | No stress, strain, material properties, or structural solver are present. |

The component tree selects engine parts and blades; the casing can be hidden; camera reset restores the initial framing. The telemetry is updated from the active slice and includes its grid version and data-source label.

Offline, saved contour images do show model temperature slices at selected times (0, 5, and 10 seconds). Those are generated artifacts, not the time behavior of the current interactive dashboard.

## 4. APIs and the data they use

The project uses **FastAPI** for HTTP endpoints and **Uvicorn** to run the ASGI application. The frontend uses the browser's native `fetch()` API. Three.js and React Three Fiber handle 3D rendering. These are local project APIs; the prediction flow does not call an external cloud or third-party prediction service.

There is now **one supported FastAPI application**. `backend.main:app` includes the prediction-grid router from `backend.api`, so the dashboard and prediction routes share one service and CORS configuration.

### Main dashboard API: `backend.main:app`

This is the application used by the current dashboard when running Uvicorn on port 8000.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Reports backend status. |
| `GET /api/grid-data?offset=&limit=` | Legacy endpoint returning paginated coordinates and temperatures. |
| `GET /api/coordinates` | Returns coordinate-grid data. |
| `GET /api/coordinate-grid` | Alias for coordinate-grid data. |
| `GET /coordinate_grid.json` | Coordinate-grid alias and frontend fallback path. |
| `GET /api/temperatures` | Returns paginated temperatures. |
| `GET /api/temperature-data` | Legacy temperature alias. |
| `GET /mesh?grid_size=` | Generates a sample regular 3D point grid; it is not a turbine surface mesh. |
| `GET /experimental-preview` | Returns a generated experimental preview JSON file. |
| `GET /api/metadata` | Returns prediction-grid dimensions, coordinates, supported times, units, and grid version. |
| `GET /api/temperature?time_s=` | Returns one supported `[y, x]` PINN temperature slice and its range. |
| `GET /api/temperature-grid` | Returns the complete saved `[time, y, x]` grid for local playback. |
| `GET /api/temperature-volume-grid` | Generates a synthetic `[time, z, y, x]` volume for 3D displays. |
| `GET /api/model-info` | Reports the model/grid context and scientific limitations. |

The enhanced dashboard uses the metadata and temperature endpoints above, which read `results/temperature_grid/temperature_grid.npy` and `temperature_grid_metadata.json`. The older static generated-grid endpoints remain available for compatibility but are not the enhanced dashboard's prediction source. `/api/health` reports service and grid availability/version.

The router validates that the saved grid shape and metadata match the documented contract `[time, y, x]`. Unsupported time samples return a client error; missing or invalid prediction artifacts produce an explicit unavailable response. The API returns a SHA-256-derived grid version so clients can identify the loaded artifact.

`GET /api/temperature-grid` provides all 11 saved 2D slices in one response for local playback. `GET /api/temperature-volume-grid` generates a deterministic `[time, z, y, x]` volume by adding a decaying sinusoidal depth mode to the saved 2D field. It has 17 depth samples over 0–0.03 m, an initial 15 K mode amplitude, and uses the benchmark diffusivity `5e-6 m^2/s`. This is a synthetic visualization dataset, not a trained 3D PINN or validated engine result. The 3D views render its temperature surface and three orthogonal slice planes.

The frontend API base is configurable with `VITE_API_BASE_URL`; absent that setting, local development uses the Vite `/api` proxy. The backend's allowed CORS origins are configurable through `AEROTWIN_CORS_ORIGINS`.

## 5. What the saved evaluation results say

The committed validation report in `docs/week2_accuracy_summary.md` and `results/day3_validation_metrics.csv` records:

| Measurement | Recorded result | Interpretation |
| --- | ---: | --- |
| PINN MAE on 3,432 held-out samples | 13.1788 K | Model prediction error against the analytical solution. |
| PINN RMSE on held-out samples | 16.2856 K | Root-mean-square prediction error. |
| Maximum absolute PINN error | 73.6059 K | Largest observed test-sample error. |
| PDE-residual MAE on 512 samples | 1.4617 K/s | Physics residual magnitude on the sampled points. |
| Exported prediction grid | `[11, 31, 51]` | 17,391 finite predictions across time, y, and x. |

The much smaller analytical-formula-vs-reference error (MAE about `0.000020 K`) checks the consistency of the analytical benchmark and dataset. It is **not** the trained PINN's prediction error. The model's recorded error and residual should be treated as a baseline for improvement, not as proof of engineering-grade accuracy.

The legacy dashboard artifact is separate: its 1,722 values span about 300–340.23 K, while the exported PINN grid spans about 224.94–805.79 K. The enhanced UI uses the exported PINN grid, but legacy `/api/grid-data` still serves the older static artifact. The substantial ranges/errors warrant review before scientific interpretation.

## 6. Project strengths and gaps

### Strengths

- The core PINN, heat-equation residual, boundary losses, and derivative-based checks are separated into understandable modules.
- Dataset readers validate inputs and report skipped rows instead of silently accepting malformed tables.
- Training artifacts, model checkpoints, analytical validation, and generated temperature fields are present.
- The meshing module includes geometry validation and OBJ/STL support.
- Automated tests cover model shape/derivatives, PDE and boundary losses, dataset loading, meshing, checkpointing, and the main API.

### Important gaps

1. **The engine visualization and per-blade table are illustrative.** The assembly is procedural and sample coordinates are mapped into a synthetic field; geometry, coordinate registration, and boundary conditions are not validated against CAD or a real turbine.
2. **Two temperature artifact paths remain.** The enhanced UI uses the exported PINN grid, while legacy `/api/grid-data` routes still serve a separate static generated artifact. Avoid conflating their values.
3. **Stress is not calculated.** The UI now disables this mode, but there is no stress/strain solver or material model.
4. **The trained model remains 2D.** The added 3D volume is a mathematical visualization extension, not independent model inference. `backend/models/derivatives.py` expects four input columns `[x, y, z, t]`, but `ThermalPINN` accepts three `[x, y, t]`; a real 3D model needs 3D data, training, and validation.
5. **Experimental data are not part of the current trainer.** The loader can parse Tecplot `.dat` archives and there is an IR normalization helper, but `train.py` uses the synthetic CSV archive.
6. **Frontend automated coverage is still limited.** Unit/component tests cover API parsing and key dashboard behavior; there is no committed browser-driven end-to-end suite.
7. **The saved Day 2 checkpoint is not a complete training-resume checkpoint.** The current `thermal_pinn_day2.pth` contains model weights and configuration but no epoch or optimizer state, so loading it warm-starts the model rather than restoring the exact training session.

## 7. Recommended feature plan

### Implemented in this update

- Connected integer-second playback to the exported PINN grid, with loading/error handling and focused tests.
- Mounted prediction endpoints into the main FastAPI app, validated the grid contract, exposed model/grid information, and made the frontend API base and CORS origins configurable.
- Added a procedural multi-stage engine illustration, component controls, 2D field views, comparison, profile, and probe interactions.
- Added a generated synthetic 3D volume, temperature surface, orthogonal slices, and per-blade sample table. The 2D and synthetic 3D values are shown in separate columns.
- Changed heatmap rendering to canvas and preloaded all 2D timesteps so playback can update locally rather than rebuilding thousands of DOM cells per step.
- Disabled thermal stress because the project has no stress calculation.

### Recommended next work

1. **Validate the thermal field mapping.** The current procedural proxy is a UI demonstration only. Before engineering use, replace it with validated geometry, establish matching coordinate frames and units, and test the 2D-to-surface interpolation against known points or a manufactured analytical field. Keep the proxy label until this validation is complete.

2. **Develop scientific validation.**
   - Report model error and PDE residual over repeatable train/validation/test splits, with comparison plots and uncertainty.
   - Add unit/shape checks between measured IR/PIV/anemometry data and model inputs before using experimental data for training.
   - Keep synthetic and experimental metrics separate so synthetic benchmark accuracy is not mistaken for real turbine validation.

3. **Add real stress analysis only when justified.**
   - A real stress feature needs material properties, thermal expansion, boundary/loading assumptions, and a structural model or solver. Document validation against an appropriate benchmark before presenting it as a prediction.

4. **Improve maintainability and usability.**
   - Add browser end-to-end tests for API states, timestep changes, visualization modes, and camera controls.
   - Record model/checkpoint provenance, training configuration, and data version alongside each exported grid.
   - Store the epoch and optimizer state in checkpoints, and distinguish a true resume from a warm start.
   - Add a compact dashboard panel for model accuracy, units, selected time, and whether the current field is synthetic or experimentally calibrated.

## 8. Running and checking the project

From the repository root, run the main backend:

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In another PowerShell terminal, run the frontend:

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Useful checks:

```powershell
python -m pytest -q
Set-Location frontend
npm run lint
npm run build
```

The enhanced workspace was checked with **45 passing Python tests**, **12 passing frontend tests**, frontend lint/build, and browser smoke tests for playback, 3D surface/slice views, and all 74 per-blade output rows. A successful local build/run verifies software integration; it does not establish physical validation of a real turbine.

## Project file map

- `backend/main.py` — API used by the current dashboard.
- `backend/api.py` — prediction-grid router included by the main application.
- `backend/data/dataset_loader.py` — synthetic and experimental dataset loading.
- `backend/models/pinn_model.py` — current 2D transient PINN.
- `backend/physics/` — heat-equation and boundary-condition losses.
- `backend/train.py` — model training, checkpointing, and training plots.
- `backend/export_temperature_grid.py` — regular-grid inference export.
- `backend/validate_day3.py` — analytical and PDE-residual evaluation.
- `backend/data/meshing.py` — geometry and coordinate-grid utilities.
- `frontend/src/App.jsx` — dashboard controls and API loading.
- `frontend/src/api/client.js` — frontend API requests and response validation.
- `frontend/src/components/TurbineBladeCanvas.jsx` — Three.js visualization.
- `frontend/src/components/TemperatureViews.jsx` — canvas field, comparison, profile, probes, and per-blade outputs.
- `frontend/src/components/TemperatureVolumeView.jsx` — synthetic 3D surface and orthogonal slices.
- `frontend/src/components/engineComponents.js` — engine component identifiers and labels.
- `tests/` — backend unit and API tests.
- `frontend/src/App.test.jsx` and `frontend/src/api/client.test.js` — frontend tests.
- `results/` — saved metrics, plots, and exported temperature-grid artifacts.

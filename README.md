# AeroTwin: Physics-Informed Neural Networks (PINNs) for Industrial Digital Twins

**AeroTwin** is a Scientific Machine Learning (SciML) system designed to predict thermal stress and heat distribution across a 3D aerospace turbine blade. Instead of relying solely on massive datasets or slow Computational Fluid Dynamics (CFD) simulations, AeroTwin embeds Navier-Stokes and thermodynamic Partial Differential Equations (PDEs) directly into the neural network's loss function.

## Key Modules
- **SciML Engine (PyTorch & DeepXDE):** Solves forward and inverse heat PDEs using automatic differentiation.
- **Physics-Based Loss Functions:** Penalizes predictions that violate conservation of mass, momentum, and energy.
- **Data Ingestion & Meshing (Python & NumPy):** Converts 3D turbine blade CAD geometry into spatial collocation grids.
- **Digital Twin Dashboard (React & Three.js/Plotly 3D):** Interactive 3D heatmap visualizer with time-series playback and CFD benchmark comparisons.

## Thermal PINN

The `ThermalPINN` maps `(x, y, t)` coordinates to a temperature prediction in Kelvin. It normalizes the physical inputs and output, uses `tanh` activations for smooth higher-order derivatives, and initializes weights with Xavier-uniform values and biases to zero.

Training uses adaptive data/PDE loss weighting and saves the lowest-loss model as `saved_models/thermal_pinn_best.pth`. Epoch losses and the evolving component weights are exported to `results/day2_training_history.json` and `results/day2_training_history.csv`.

Generate the 21-step temperature grid with batched inference. The exporter uses
the best checkpoint when available and falls back to the standard Day 2 model:

```powershell
.\.venv\Scripts\python.exe -m backend.inference
```

Compare a data-only neural network with a physics-informed model using the same
seed, sensor batches, and held-out reference points:

```powershell
.\.venv\Scripts\python.exe -m backend.ablation --epochs 1000 --seed 42
```

The side-by-side MAE, RMSE, and MSE are written to
`results/ablation_comparison.csv` and `results/ablation_comparison.json`.
For low-latency point queries, call `GET /predict/point?x_m=0.05&y_m=0.03&time_s=5`;
the checkpoint is loaded once and reused for later requests.

See [docs/AI_ML_VIVA_AND_MODEL_CARD.md](docs/AI_ML_VIVA_AND_MODEL_CARD.md) for
architecture and adaptive-weighting notes, convergence and ablation results,
model limitations, and a live-demo Q&A guide.

## Dataset loading

`backend.data.dataset_loader.load_dataset()` loads the synthetic thermal PINN archive used by training. Its point tensors have shape `(N, 3)` in `(x, y, t)` order, and temperature/measurement tensors have shape `(N, 1)`. Values are float32; coordinates are in metres, time is in seconds, and temperatures and measurement standard deviations are in kelvin. Incomplete, non-numeric, non-finite, or out-of-domain CSV rows are skipped with a `DatasetWarning`; an empty required table or train/test split raises an error.

The experimental Anemometry, IR, and PIV archives contain Tecplot ASCII `.dat` files and do not share the synthetic PINN schema. Load their point data separately with `load_raw_dataset(zip_path)`. The result maps each `.dat` filename to its values tensor `(N, number_of_variables)`, ordered variable names, recognized native unit labels, and row counts. Values are not converted; an unknown native unit is reported as `None`. Invalid or missing point rows are skipped with a `DatasetWarning`. Layout packages, documents, and spreadsheets in those archives are not parsed.

## Local Python setup (Windows PowerShell)

Create a virtual environment and install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

All Python dependencies are version-pinned in `requirements.txt`. Verify
PyTorch and DeepXDE with the PyTorch backend:

```powershell
$env:DDE_BACKEND = "pytorch"
.\.venv\Scripts\python.exe -c "import torch, deepxde; print('PyTorch:', torch.__version__); print('DeepXDE:', deepxde.__version__); print('DeepXDE backend:', deepxde.backend.backend_name)"
```

## Project Roadmap (4-Week Plan)
- **Week 1:** 2D/3D Heat Equation modeling (PyTorch) & React 3D blade mesh setup.
- **Week 2:** DeepXDE integration, custom autograd physics loss, & collocation point generation.
- **Week 3:** Inverse problem solving (thermal conductivity discovery) & 10-second time-series UI playback.
- **Week 4:** GPU acceleration for dense 3D meshes & PINN vs. CFD performance benchmarks.

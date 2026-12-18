# AeroTwin: Physics-Informed Neural Networks (PINNs) for Industrial Digital Twins

**AeroTwin** is a Scientific Machine Learning (SciML) system designed to predict thermal stress and heat distribution across a 3D aerospace turbine blade. Instead of relying solely on massive datasets or slow Computational Fluid Dynamics (CFD) simulations, AeroTwin embeds Navier-Stokes and thermodynamic Partial Differential Equations (PDEs) directly into the neural network's loss function.

## Key Modules
- **SciML Engine (PyTorch & DeepXDE):** Solves forward and inverse heat PDEs using automatic differentiation.
- **Physics-Based Loss Functions:** Penalizes predictions that violate conservation of mass, momentum, and energy.
- **Data Ingestion & Meshing (Python & NumPy):** Converts 3D turbine blade CAD geometry into spatial collocation grids.
- **Digital Twin Dashboard (React & Three.js/Plotly 3D):** Interactive 3D heatmap visualizer with time-series playback and CFD benchmark comparisons.

## Thermal PINN

The `ThermalPINN` maps `(x, y, t)` coordinates to a temperature prediction in Kelvin. It normalizes the physical inputs and output, uses `tanh` activations for smooth higher-order derivatives, and initializes weights with Xavier-uniform values and biases to zero.

## Local Python setup (Windows PowerShell)

Create a virtual environment and install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify PyTorch and DeepXDE with the PyTorch backend:

```powershell
$env:DDE_BACKEND = "pytorch"
.\.venv\Scripts\python.exe -c "import torch, deepxde; print('PyTorch:', torch.__version__); print('DeepXDE:', deepxde.__version__); print('DeepXDE backend:', deepxde.backend.backend_name)"
```

## Project Roadmap (4-Week Plan)
- **Week 1:** 2D/3D Heat Equation modeling (PyTorch) & React 3D blade mesh setup.
- **Week 2:** DeepXDE integration, custom autograd physics loss, & collocation point generation.
- **Week 3:** Inverse problem solving (thermal conductivity discovery) & 10-second time-series UI playback.
- **Week 4:** GPU acceleration for dense 3D meshes & PINN vs. CFD performance benchmarks.

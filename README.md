# AeroTwin - Physics-Informed Neural Networks for Thermal Digital Twins



## 1. Project Overview



AeroTwin is a Scientific Machine Learning (SciML) project focused on using Physics-Informed Neural Networks (PINNs) to model and predict heat transfer in aerospace turbine components.



The goal is to combine machine learning with physical equations so that the model learns from available data while respecting the underlying laws of heat transfer.



The current implementation focuses on a **2D transient heat-transfer problem** using the provided synthetic dataset. This work forms the foundation for future development towards 3D turbine-blade thermal simulations and digital twin applications.



## 2. Current Implementation



The current 2D PINN implementation includes:



- A PyTorch-based neural network for temperature prediction.

- Physical input normalization and temperature scaling.

- Automatic differentiation for calculating spatial and temporal derivatives.

- Heat-equation residual calculation.

- Sensor-data-based training.

- Initial and boundary condition enforcement.

- Mini-batch training and model checkpoint saving.

- Evaluation using held-out reference data.

- Visualization of predicted temperatures and model errors.



## 3. Physics Formulation



The current implementation solves the 2D transient heat equation:



$$

\frac{\partial T}{\partial t}

=

\alpha

\left(

\frac{\partial^2 T}{\partial x^2}

\+

\frac{\partial^2 T}{\partial y^2}

\right)

$$



Where:



- T = Temperature (K)

- t = Time (s)

- x, y = Spatial coordinates (m)

- Î± = Thermal diffusivity (mÂ²/s)



The PDE residual is calculated as:



$$

f =

\frac{\partial T}{\partial t}

-

\alpha

\left(

\frac{\partial^2 T}{\partial x^2}

\+

\frac{\partial^2 T}{\partial y^2}

\right)

$$



The model is trained by minimizing a combined loss consisting of sensor-data loss, PDE residual loss, boundary-condition loss and initial-condition loss.



## 4. Dataset Information



The current implementation uses the AeroTwin synthetic PINN dataset.



| Parameter | Value |

|---|---:|

| Spatial dimension | 2D |

| X domain | 0 to 0.1 m |

| Y domain | 0 to 0.06 m |

| Time domain | 0 to 10 s |

| Thermal conductivity | 20 W/(mÂ·K) |

| Density | 8000 kg/mÂ³ |

| Specific heat | 500 J/(kgÂ·K) |

| Thermal diffusivity | 5 Ã— 10â»â¶ mÂ²/s |

| Boundary temperature | 300 K |



The dataset includes sensor measurements, boundary conditions, initial conditions, collocation points and reference temperature fields.



The reference test split is kept separate from the training process and is used for model evaluation.



## 5. Project Structure



```text

AeroTwin_PINN/

â”‚

â”œâ”€â”€ backend/

â”‚   â”œâ”€â”€ models/

â”‚   â”‚   â””â”€â”€ pinn_model.py

â”‚   â”‚

â”‚   â”œâ”€â”€ physics/

â”‚   â”‚   â”œâ”€â”€ boundary_conditions.py

â”‚   â”‚   â””â”€â”€ pde_residual.py

â”‚   â”‚

â”‚   â”œâ”€â”€ data/

â”‚   â”‚   â””â”€â”€ dataset_loader.py

â”‚   â”‚

â”‚   â”œâ”€â”€ train.py

â”‚   â””â”€â”€ visualize_results.py

â”‚

â”œâ”€â”€ data/

â”‚   â””â”€â”€ AeroTwin_Synthetic_PINN_Dataset.zip

â”‚

â”œâ”€â”€ tests/

â”‚   â”œâ”€â”€ test_analytical_pde.py

â”‚   â”œâ”€â”€ test_boundary_conditions.py

â”‚   â””â”€â”€ test_pde_residual.py

â”‚

â”œâ”€â”€ saved_models/

â”œâ”€â”€ results/

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md

```



## 6. Model Training



The training workflow uses four main loss components:



1. **Sensor Loss:** Measures the difference between predicted and measured temperatures, with sensor uncertainty weighting.

2. **PDE Loss:** Penalizes violations of the heat equation.

3. **Boundary Loss:** Enforces the prescribed boundary temperatures.

4. **Initial Condition Loss:** Ensures that the predicted temperature matches the initial temperature distribution.



The training script uses the Adam optimizer and saves trained model checkpoints for later evaluation.



## 7. Running the Project



### Step 1: Activate the Python virtual environment



```powershell

.\.venv\Scripts\Activate.ps1

```



### Step 2: Run the training script



```powershell

python -m backend.train

```



### Step 3: Run the automated tests



```powershell

python -m pytest -v

```



### Step 4: Generate prediction and error visualizations



```powershell

python -m backend.visualize_results

```



## 8. Testing and Validation



The current test suite covers:



- Dirichlet boundary-condition loss.

- Initial-condition loss.

- Neumann boundary-condition loss.

- Heat-equation residual calculations.

- Input validation.

- Analytical verification using a known heat-equation solution.



**Latest verified result: All 8 automated tests passed.**



The trained model has also been evaluated using held-out reference temperature data, with prediction and error visualizations generated for analysis.



## 9. Current Limitations



The current implementation is based on a 2D synthetic heat-transfer benchmark. It is not yet a validated 3D turbine-blade thermal model.



Further development requires:



- Actual turbine-blade CAD geometry or mesh data.

- Material properties for the turbine blade.

- Project-specific initial temperature conditions.

- Surface temperature and heat-flux boundary conditions.

- Validation against appropriate simulation or experimental reference data.



## 10. Future Development Roadmap



The broader AeroTwin project aims to expand the current implementation through the following stages:



- **Week 1:** Heat-equation modeling, physics-based losses and initial 2D/3D geometry preparation.

- **Week 2:** DeepXDE integration, improved physics constraints and collocation-point generation.

- **Week 3:** Inverse thermal-property estimation and interactive temperature visualization.

- **Week 4:** GPU acceleration, 3D


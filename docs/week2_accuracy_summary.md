 # Week 2 – Accuracy Summary and Validation Report

## 1. Project Overview

This report summarizes the analytical validation and accuracy evaluation of the AeroTwin PINN model developed during Week 2.

The project uses a synthetic 2D transient heat-transfer benchmark governed by the heat equation.

## 2. Model Configuration

- Model: Physics-Informed Neural Network (PINN)
- Framework: PyTorch
- Spatial dimensions: 2D (x, y)
- Time domain: 0–10 seconds
- X domain: 0–0.1 m
- Y domain: 0–0.06 m
- Thermal diffusivity: 5 × 10⁻⁶ m²/s
- Checkpoint training epochs: 1000

## 3. PINN Accuracy Results

The trained model was evaluated against the analytical reference solution using 3,432 test samples.

| Metric | Result |
|---|---:|
| MAE | 13.1788 K |
| RMSE | 16.2856 K |
| Maximum absolute error | 73.6059 K |

## 4. Analytical Reference Formula Validation

The analytical reference formula was independently checked for mathematical consistency.

| Metric | Result |
|---|---:|
| MAE | 0.000020 K |
| RMSE | 0.000033 K |
| Maximum absolute error | 0.000122 K |

**Note:** These values measure analytical formula consistency, not trained PINN prediction accuracy.

## 5. PDE Residual Results

The PDE residual was evaluated using 512 samples.

| Metric | Result |
|---|---:|
| PDE residual MAE | 1.4617 K/s |
| PDE residual RMSE | 1.7358 K/s |
| Maximum absolute PDE residual | 4.3080 K/s |

## 6. Temperature Grid Export

The exported temperature prediction grid was verified.

- Array dimensions: 11 × 31 × 51
- Total predictions: 17,391
- Data type: float32
- All values finite: Yes
- Temperature unit: Kelvin

## 7. Automated Testing

The project test suite was executed using pytest.

**Result:** 15 tests passed, with 4 subtests passed.

The tests cover analytical PDE validation, boundary conditions, PDE residual calculations, input validation, and gradient propagation.

## 8. Conclusion

Week 2 established the core PINN thermal modelling and validation workflow, including analytical reference checks, PDE residual evaluation, temperature grid export, and automated testing.

The trained model's prediction error and PDE residual results are documented above and should be used as the baseline for future improvements.

**Scope note:** The current benchmark is a synthetic 2D heat-transfer problem. These results do not establish validated performance on a real aerospace turbine blade or a 3D CFD benchmark.
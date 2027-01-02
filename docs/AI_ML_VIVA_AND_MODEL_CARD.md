# AeroTwin PINN: AI/ML Viva Notes and Model Card

## Viva quick reference

### Model architecture

- **Task:** predict temperature \(T\) from \((x, y, t)\) for a synthetic, transient 2D heat-transfer benchmark.
- **Network:** fully connected multilayer perceptron, `[3, 64, 64, 64, 1]`; three 64-unit hidden layers use `tanh`.
- **Input:** metres and seconds, scaled by `[0.1, 0.06, 10]`.
- **Output:** kelvin, denormalized with center `550 K` and scale `250 K`.
- **Initialization:** Xavier-uniform weights and zero biases.
- **Physics:** \(T_t = \alpha(T_{xx}+T_{yy})\), with \(\alpha = 5 \times 10^{-6}\,\mathrm{m^2/s}\). PyTorch autograd supplies the first and second derivatives.
- **Training:** Adam, learning rate `0.001`, batch size `256`, up to `1000` epochs, seed `42`.

This is a 2D thermal model. The turbine-like 3D dashboard is an illustrative visualization, not a trained 3D blade solver or a validated digital twin.

### Losses and adaptive weighting

The trainer minimizes a weighted sum of:

1. **Sensor/data loss:** squared prediction error against sensor temperatures, normalized by `250 K` and weighted inversely by the squared measurement standard deviation.
2. **PDE loss:** squared heat-equation residual at collocation points, normalized by `250 K / 10 s`.
3. **Boundary loss:** Dirichlet boundary-condition error, normalized by `250²`.
4. **Initial-condition loss:** initial-temperature error, normalized by `250²`.

The sensor coefficient remains `1`; the PDE coefficient adapts using exponential moving averages of sensor and PDE losses. At each update, the PDE coefficient is multiplied by \((\mathrm{EMA}_{data}/\mathrm{EMA}_{PDE})^{0.05}\), then clipped to `[0.1, 10]`. Boundary and initial-condition coefficients remain `2` and `1`. This helps balance the data and PDE terms; it does not guarantee convergence or physical accuracy.

Do not compare the displayed component values as if they were in the same units: the trainer reports normalized squared losses, while the validation report's PDE residual metrics are in `K/s` and prediction errors are in `K`.

### Convergence and interpretation

The checked-in 1,000-epoch history records normalized total loss decreasing from `4.2038` at epoch 1 to `0.02213` at epoch 1000. It is stochastic and not strictly monotonic; its recorded minimum is `0.01922`. The separate normalized data and PDE losses can move in opposite directions while their weighted sum is optimized.

For the saved checkpoint's held-out analytical-reference evaluation, the reported MAE is `13.1788 K`, RMSE is `16.2856 K`, and maximum absolute error is `73.6059 K` on 3,432 samples. A low training loss is not a substitute for held-out evaluation.

The checked-in training-history artifacts predate the current history schema: the CSV has six columns and the JSON does not include the adaptive-weight values. They show component losses, but cannot substantiate a plot or claim about the historical \(\lambda_{PDE}\) trajectory. A newly generated history from the current trainer records the weights.

### Ablation benchmark

The saved ablation compares a data-only neural network with a PINN using sensor, PDE, boundary, and initial-condition losses. Both variants use seed `42`, the same sensor batches, `1000` epochs, and the same 3,432 held-out reference points.

| Held-out metric | Data-only NN | PINN with physics | Relative reduction |
| --- | ---: | ---: | ---: |
| MAE | 9.2525 K | 7.4976 K | 18.97% |
| RMSE | 12.5240 K | 9.9510 K | 20.54% |
| MSE | 156.8505 K² | 99.0229 K² | 36.87% |

This is one controlled run on synthetic data, not a repeated-seed significance study. The ablation supports the conclusion that the physics-informed configuration performed better on this test split; it does not isolate adaptive weighting as the cause, since all physics terms are added together. These ablation numbers are from freshly trained comparison variants and should not be conflated with the separate saved-checkpoint validation above.

## Model card

### Model details

- **Name:** AeroTwin ThermalPINN
- **Type:** Physics-informed fully connected neural network (PINN)
- **Framework:** PyTorch
- **Input / output:** `[x_m, y_m, t_s]` → `temperature_K`
- **Architecture:** three 64-unit `tanh` hidden layers
- **Primary implementation:** [`backend/models/pinn_model.py`](../backend/models/pinn_model.py), [`backend/train.py`](../backend/train.py), and [`backend/physics/pde_residual.py`](../backend/physics/pde_residual.py)

### Intended use

Educational and research demonstration of combining synthetic temperature observations with a 2D heat-equation constraint, and for exploring PINN training and visualization workflows.

### Out-of-scope use

Do not use this model for operational turbine monitoring, flight or safety decisions, thermal-stress estimates, component design, or quantitative prediction on real engine geometry or measurements. It has not been validated for those purposes.

### Data

Training and evaluation use the synthetic dataset in `data/AeroTwin_Synthetic_PINN_Dataset.zip`, covering `x = 0–0.1 m`, `y = 0–0.06 m`, and `t = 0–10 s`. The loader provides 600 sensor samples, 1,500 boundary samples, 20,000 collocation points, 1,500 initial-condition samples, and 13,959/3,432 reference train/test samples. Experimental Anemometry, IR, and PIV archives are not used by this training run.

### Training procedure

Training uses seed `42`, Adam with learning rate `0.001`, batch size `256`, and 1,000 epochs. The optimized objective combines uncertainty-weighted sensor error, adaptively weighted PDE residual, Dirichlet boundary loss, and initial-condition loss. The best checkpoint is selected by the lowest training total loss; that selection criterion is not test-set model selection.

### Evaluation

- Saved-checkpoint evaluation against the analytical reference: MAE `13.1788 K`, RMSE `16.2856 K`, maximum absolute error `73.6059 K` on 3,432 held-out points.
- PDE residual on 512 sampled points: MAE `1.4617 K/s`, RMSE `1.7358 K/s`, maximum absolute residual `4.3080 K/s`.
- Single-run ablation: the physics-informed variant reached MAE `7.4976 K` vs. `9.2525 K` for data-only, and RMSE `9.9510 K` vs. `12.5240 K`.

See [`week2_accuracy_summary.md`](week2_accuracy_summary.md) and [`../results/ablation_comparison.json`](../results/ablation_comparison.json) for the committed metrics.

### Limitations and risks

- Results are from a synthetic 2D benchmark; experimental-data performance is unknown.
- The test set and ablation represent one split and one seed; no repeated-run uncertainty or confidence intervals are reported.
- Checkpoint accuracy is imperfect, with a maximum observed error above `73 K`; training convergence does not establish acceptable engineering accuracy.
- The 3D dashboard field is a visualization extension of the 2D field. It is not 3D model inference, a validated CAD mapping, or thermal-stress analysis.
- Predictions outside the documented spatial and temporal domain are unsupported.

### Monitoring and future validation

For research use, track held-out temperature errors and PDE residuals separately, retain training configuration and data provenance, and validate against independent measurements with repeated seeds and uncertainty estimates before making broader claims.

## Live demo: suggested sequence and Q&A

1. Start the backend from the repository root:

   ```powershell
   python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```

2. Start the dashboard in another PowerShell terminal:

   ```powershell
   Set-Location frontend
   npm run dev -- --host 127.0.0.1 --port 5173
   ```

3. Show the selected time slice in the dashboard, then open `results/day2_loss_convergence.png` for training behavior and `results/ablation_comparison.csv` for the side-by-side benchmark. If asked about model scope, distinguish the 2D prediction from the illustrative 3D display.

**Q: Did training converge?**

The recorded weighted training loss fell substantially over 1,000 epochs, although individual minibatch losses fluctuate and the final loss is slightly above its recorded minimum. Held-out errors and PDE residuals are reported separately; loss reduction alone does not prove generalization or physical validity.

**Q: What is the difference between data loss and physics loss?**

Data loss measures agreement with sensor temperatures. Physics loss penalizes violations of the heat equation at collocation points; boundary and initial-condition losses add other physics constraints. They are differently normalized training terms, so compare their role and trends rather than interpreting raw magnitudes as common-unit errors.

**Q: How much does physics help in the ablation?**

On this fixed synthetic split and seed, adding the full physics-informed objective lowered MAE by `18.97%` and RMSE by `20.54%` relative to the data-only network. This is evidence for this benchmark run, not proof of improved real-turbine performance or an isolated benefit from adaptive weighting.

**Q: Why do the checkpoint and ablation MAEs differ?**

They are different evaluation runs: the checkpoint report evaluates the saved Day 2 model, while ablation trains two fresh models under a controlled comparison. Quote each with its evaluation context rather than mixing the numbers.

**Q: Is this already a 3D turbine digital twin?**

No. The model solves a synthetic 2D heat equation. The engine geometry and 3D field are visualization concepts, and neither real blade-specific prediction nor thermal stress is validated or calculated.

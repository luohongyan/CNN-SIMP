# Bilateral breast gradient coil

This CPU example generates a quarter-cup copper layout for a local transverse gradient on two curved formers. Run it from the repository root with NumPy and SciPy installed. No training data or checkpoint is needed.

```sh
python -m cnnsimp.breast --smoke --out results/breast-check
python -m cnnsimp.breast --steps 520 --seed 0 --out results/breast
python -m cnnsimp.breast --conductance joule --steps 520 --seed 0 --out results/breast-joule
python -m unittest discover -s tests -p "test_breast*.py"
```

The default run follows the main comparison in Table 4. The Joule run is a separate sensitivity test from Section S7 of the Supporting Information. The two-step smoke test checks execution and can yield disconnected copper. An explicit `--steps` overrides the smoke-test default. Use a separate output directory for each run.

## Problem and optimization

- Two cups of radius 60 mm have centres at x = ±75 mm. Each has a polar cutout of 0.15 rad. A 64 × 48 grid covers one quarter cup. The field operator sums eight reflected copies. The simulation samples a representative spherical ROI of diameter 50 mm at (75, 0, −33) mm, with 515 points. The target is Bz = 0.040 (x − 0.075) in SI units. Symmetry determines the field in the other cup.
- Bilinear surface elements solve the unit-voltage problem between a ten-edge rim segment and the opposite meridian. The model uses a 3 mm sheet, copper conductivity 5.99 × 10⁷ S/m, insulating conductivity 5 × 10⁻¹⁵ S/m and a fixed SIMP exponent of 5.
- The Small decoder projects a trainable 128-vector into 16 channels on an 8 × 6 grid. Five stages use tanh, resize factors (1, 2, 2, 2, 1), global normalization, 5 × 5 convolutions with (64, 32, 16, 8, 1) output channels and trainable spatial offsets.
- A radius-1.8 filter in grid coordinates smooths the logits. The sigmoid shift enforces a 25% copper fraction weighted by physical element area. A common amplitude fits the unit-voltage field to the target by least squares. The objective adds squared field residual and resistance, each normalized by its value at uniform density 0.25, with resistance weight 1.
- Adam updates the latent vector and all network parameters using the FEM adjoint and decoder reverse pass. The projection slope β doubles every 80 iterations from 1 to 32. The learning rate is 0.02/√β and the gradient norm limit is 10. The saved density is the final evaluated iterate, immediately before the last update.
- Binary extraction ranks cells by decreasing density and chooses the cumulative area closest to the budget. A new conduction solve and amplitude fit evaluate the binary design. Connected copper cells share an edge. A conducting path must share at least one complete mesh edge with each terminal. A single node is insufficient.

## Conductance calculation

The default `--conductance global` evaluates the assembled quadratic form VᵀKV at unit voltage. The optional `--conductance joule` sums local Joule losses at every optimization step and during calibration. Each element uses voltage differences relative to its first node. The adjoint includes the derivative of this subtraction. This formulation reduces cancellation when the conductance is very small. Both modes use the same field and resistance objective.

## Reading the results

`result.npz` stores numeric arrays. The three 64 × 48 arrays `density`, `binary` and `area_m2` use increasing azimuth along axis 0 and increasing polar angle from cutout to rim along axis 1. For a flat view, transpose the layout and use a lower origin. The file includes `roi_m`, `target_T` and, for successful solves, `continuous_field_T` and `binary_field_T`.

`metrics.json` records optimization history, intermediate solver warnings, continuous and binary metrics, and the final binary validity flag. Peak and RMS residuals use the maximum absolute target field as the denominator. Resistance sums eight identical subdomain contributions at the same current magnitude. Power is the resulting resistance times current squared. The signed fitted voltage follows the code's positive potential-gradient convention. The reported current is its magnitude divided by the subdomain resistance.

Both 520-step examples with seed 0 produced one connected copper component on the reference CPU using Python 3.11.4, NumPy 1.26.4 and SciPy 1.15.2. Floating-point order and solver libraries can change the optimization trajectory.

| Conductance | Copper area (%) | Peak error (%) | RMS error (%) | Power (W) |
| --- | ---: | ---: | ---: | ---: |
| Global | 25.0061 | 16.8535 | 5.0952 | 14.4914 |
| Joule | 25.0108 | 16.7081 | 4.8629 | 15.5929 |

**Numerical limitations.** The large conductivity contrast can produce ill-conditioned intermediate solves. In the global reference run, iterations 81 and 82 (zero-based) returned negative numerical resistances. The original protocol records these states and retains their finite gradient updates. Conductance stayed positive throughout the Joule run. Nonfinite objectives or gradients stop optimization. Inspect `intermediate_state_warnings` even when the final binary design passes the connectivity and electrical checks. A layout without a terminal-spanning component receives no binary field or power estimate.

These are simulation results on the design ROI. The model omits interconnections, supply leads, and thermal and mechanical effects. Connectivity on the mesh alone cannot establish fabrication readiness.

## Method credits

The NumPy decoder follows the neural reparameterization concept of Hoyer, Sohl-Dickstein and Greydanus, *Neural reparameterization improves structural optimization* (2019). The voltage-driven FEM and adjoint formulation builds on Pan et al., *Design of small-scale gradient coils in MRI by using the topology optimization method* (2018). The bilateral geometry, symmetry operator and area-weighted projection are implemented here for the curved coil.

# Cylindrical gradient coils

Run from the repository root with NumPy, SciPy and TensorFlow installed. The CLI uses CPU defaults and respects existing thread and device environment variables.

```bash
python -m cnnsimp.cylinder --smoke --steps 2 --seed 0 --out results/check
python -m cnnsimp.cylinder --scale compact --axis x --seed 2 --out results/compact-x
python -m cnnsimp.cylinder --scale large --axis z --seed 2 --out results/large-z
python -m cnnsimp.cylinder --help
```

The first command checks execution on a 32 × 16 mesh with a reduced decoder and a coarse ROI. An empty thresholded mask is common after two steps. Use a separate output directory for each run to keep previous results.

## Settings

These are the fixed-geometry repeat experiments. Both sizes support `x`, `y` and `z`. The default example is compact `x` with seed 2. The repeat protocol uses seeds 0 through 4. A single example need not match a separately selected design.

| Setting | Compact | Large |
|---|---:|---:|
| Cylinder radius / full height (mm) | 10 / 20 | 360 / 720 |
| Spherical ROI diameter (mm) | 12 | 360 |
| Conductor thickness (mm) | 1 | 3 |
| Target gradient (mT/m) | 10 | 40 |
| Initial feature channels | 16 for x/y, 40 for z | 32 |
| Adam learning rate | 0.001 | 0.01 |
| SciPy L-BFGS-B maxiter | 0 | 80 |

The 128 × 80 mesh covers a quarter circumference and half the cylinder height. A trainable 128-vector feeds a dense layer and a 16 × 10 × C feature tensor. Five convolutional stages use 5 × 5 kernels, spatial offsets, and channel counts 4C, 2C, C, C/2 and 1. Each stage normalizes its input globally and applies tanh before any bilinear resizing. The compact decoder adds 10⁻⁶ to the standard deviation. The large decoder adds it to the variance before taking the square root.

The sigmoid projection fixes the mean at the requested volume fraction (default 0.10). A boundary-normalized cone filter of radius 2 elements, mean rescaling and clipping to [10⁻⁶, 1] follow. Clipping and binary thresholding can change the final fraction. Conductivity interpolates from 5 × 10⁻¹⁵ to 5.99 × 10⁷ S/m with SIMP exponent 5. The objective adds the squared field residual to the resistance weighted by `--alpha` (default 100), with each term normalized to its value for uniform density. The analytical adjoint supplies density sensitivities for backpropagation.

The default is 480 Adam steps with projection sharpness 1, 2, 4 and 8 over successive 120-step blocks. Full runs then call L-BFGS-B at sharpness 8. The original compact schedule calls SciPy with `maxiter=0`, which can still evaluate line-search trials. Short runs skip this stage. Pass `--lbfgs 0` to explicitly skip it or a positive count to override it. The saved design has the smallest objective among evaluated candidates, including trial points.

## Reading the output

- `result.npz` contains the octant `density` and `binary` arrays, objective history `losses`, evaluation coordinates `points_m`, and `target_T`, `continuous_field_T` and, when connected, `binary_field_T`. The fields are axial components. Plot `density.T` with the origin at the lower left for horizontal arc length and vertical axial distance.
- `metrics.json` records geometry, settings, package versions, optimization status, connectivity and calibrated field and electrical metrics. Check `optimization.numerical_stop`. Large conductivity contrasts can make the sparse solve singular. If this happens during optimization, the program warns and returns the best previous finite candidate if available. This is an early stop. Different seeds, numerical libraries and hardware can change the trajectory.

The code fits voltage separately for the continuous and binary designs by least squares on a 13³ grid clipped to the ROI. The fitted voltage is held fixed on a finer 17³ grid clipped to the same sphere. Both grids include shared points. Peak and RMS errors are percentages of the target field magnitude at the ROI pole. The current, voltage and resistance refer to one octant. Power sums the eight idealized octants.

At density ≥ 0.5, edge-sharing copper elements form components. The connected copper fraction counts copper in components touching both terminal node sets. A zero fraction gives a null binary evaluation. This test checks terminal connectivity in the design domain. The model excludes external wiring, winding interconnections and supply leads. The outputs are numerical designs for further evaluation.

## Method sources

The voltage-driven formulation follows H. Pan et al., *Design of small-scale gradient coils in MRI by using the topology optimization method*, Chinese Physics B 27, 050201 (2018). The decoder draws on S. Hoyer, J. Sohl-Dickstein and S. Greydanus, [Neural reparameterization improves structural optimization](https://arxiv.org/abs/1909.04240) (2019).

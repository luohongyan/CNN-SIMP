# Perforated cylindrical shim coils

This module implements the fixed-budget, random-initialization CNN-SIMP study for five second-order shim fields. Run it from the repository root with NumPy, SciPy and TensorFlow installed. Each invocation optimizes one target on the CPU.

```bash
python -m cnnsimp.shim --smoke --out results/shim_smoke
python -m cnnsimp.shim --target 2xy --seed 0 --steps 1000 --out results/shim_2xy_0
python -m unittest discover -s tests -p "test_shim.py"
```

Use a separate output directory for each run. Reusing a directory replaces its two result files. The smoke run defaults to two forward evaluations on the full mesh. The early binary result can be disconnected. Use the default 1,000 evaluations for a design run. Seeds 0 through 4 correspond to the repeat protocol. Changing TensorFlow, hardware or numerical libraries can change the trajectory.

## Model and settings

The cylinder has radius 0.50 m, length 1.20 m and four nominal 0.30 m by 0.30 m windows centered at the equator at 45°, 135°, 225° and 315°. The mesh excludes cells whose centers lie in a window. A 64 × 40 octant has 2,320 admissible elements, of which 464 are retained in the binary design. The sheet is 3 mm thick. Its conductivity is interpolated from 5 × 10⁻¹⁵ to 5.99 × 10⁷ S/m with SIMP exponent 5. The unit-potential boundary spans the first eighth of the top edge. The right edge is grounded.

All targets have an analytical peak magnitude of 10 µT on the spherical region of interest of radius *r* = 0.15 m. Multiply the following shapes by 10 µT. The last column gives signs of the reflected surface currents across the x, y and z coordinate planes.

| `--target` | Shape | Default α | Signs |
|---|---|---:|---|
| `2xy` | 2xy/r² | 5 | + + + |
| `xz` | 2xz/r² | 1 | + − − |
| `yz` | 2yz/r² | 30 | − + − |
| `x2_minus_y2` | (x² − y²)/r² | 30 | − − + |
| `2z2_minus_x2_minus_y2` | (2z² − x² − y²)/(2r²) | 30 | − − + |

The loss combines the least-squares field residual and α times the resistance, each normalized by its value at uniform admissible density 0.20. Use `--alpha` to override the target-specific weight. A 128-component trainable latent vector feeds a dense layer producing 9 × 6 × 24 features. Three bilinear upsampling stages with 5 × 5 convolutions (64, 32 and 16 channels) and a final single-channel convolution yield nodal logits. Convolution inputs use global normalization and tanh. Four-node averaging, a radius-2 cone filter and standardization over the admissible cells precede the volume-constrained sigmoid. Its slope doubles after 120, 260, 420 and 600 evaluations, starting at 1. The FEM adjoint and the implicit derivative of the volume shift supply the gradients for Adam (learning rate 0.0006, global norm cap 5). The final evaluated density is ranked directly, without checkpoint selection or connectivity repair.

## Reading the output

* `result.npz` contains `density`, `binary`, `allowed` in octant order [arc, z], the `loss` trace, the evaluation coordinates `points_m`, the desired `target_T` and, for connected designs, `prediction_T`. Plot the transpose of each 2D layout with the origin at the lower left. The right boundary lies at π/2 and the top at z = 0.60 m.
* `metrics.json` records settings, the final continuous objective and binary connectivity. The connected fraction counts all cells in edge-connected components touching both terminal node sets. If no such component exists, the status is `disconnected` and the module withholds electrical and field scores.
* For a connected mask, the FEM is solved again. A signed octant voltage minimizes the squared field error at 257 points of a 9-per-axis grid. The voltage is held fixed for evaluation at 925 points of a denser 13-per-axis grid. These grids overlap. The peak residual percentage divides the maximum absolute error by the **sampled** maximum absolute target on that denser grid. For the three cross terms this sampled peak is about 8.889 µT. The relative L2 percentage uses the target L2 norm.
* The current is the absolute fitted octant current. Resistance and power assume eight identical octants in series, excluding interconnects and leads. The mirrored field model does not verify a physical series route. Connectivity alone does not imply a good field fit. The two even targets can have large residuals and very small fitted currents under this terminal arrangement. Check the residual before interpreting low power.

## Method background

The voltage-driven surface formulation follows Pan et al., *Chinese Physics B* 27, 050201 (2018). The multiscale neural parameterization draws on Hoyer, Sohl-Dickstein and Greydanus, *Neural Reparameterization Improves Structural Optimization* (arXiv:1909.04240). The module implements the perforated-cylinder study with an analytic FEM adjoint and a TensorFlow decoder. It requires no pretrained weights or external geometry files.

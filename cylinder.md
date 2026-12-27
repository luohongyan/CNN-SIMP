# Cylindrical gradient coils

Run the commands from the source directory with the dependencies in `requirements.txt`. The smoke check uses two Adam steps on a 32 × 16 mesh with a reduced decoder. An empty thresholded mask is common after two steps.

```bash
python -m cnnsimp.cylinder --smoke --out results/check
python -m cnnsimp.cylinder --scale large --axis x --out results/large-x
python -m cnnsimp.cylinder --scale compact --axis x --out results/compact-x
python -m cnnsimp.cylinder --protocol repeat --scale compact --axis x --seed 2 --out results/repeat-x
python -m cnnsimp.cylinder --help
```

## Main comparison

The default `--protocol main` implements the CNN-SIMP settings for Table 2. Both sizes support x, y and z gradients. A trainable latent vector of length 128 feeds a dense layer. The convolution kernels are 5 × 5 and the design mesh contains 128 × 80 elements per octant.

| Parameter | Compact | Large |
|---|---:|---:|
| Cylinder radius / full height (mm) | 10 / 20 | 360 / 720 |
| Spherical ROI diameter (mm) | 12 | 360 |
| Copper thickness (mm) | 1 | 3 |
| Target gradient (mT/m) | 10 | 40 |
| Decoder output | Element logits | Nodal logits |
| Initial tensor | 16 × 10 × C | 17 × 11 × 24 |
| Convolution widths | 4C, 2C, C, C/2, 1 | 64, 32, 16, 1 |
| Adam learning rate | 0.001 | 0.01 |

For compact coils, C is 16 for x and y and 40 for z. Spatial offsets are trainable. The large decoder projects nodal logits with weights proportional to the number of adjacent elements. The projected corner values are averaged within each element. Both designs then use a boundary-normalized cone filter of radius two elements, mean rescaling and clipping to [10⁻⁶, 1].

The initial seed is 13. The main protocol inherits the system thread settings used by the numerical libraries. The objective combines the squared field residual with a resistance penalty of weight 100, each normalized to its value at uniform density. Conductivity varies from 5 × 10⁻¹⁵ to 5.99 × 10⁷ S/m with SIMP exponent 5. The nominal copper fraction is 0.10. The projection slope increases from 1 to 2, 4 and 8 at updates 120, 240 and 360. The design with the lowest objective among the 480 pre-update Adam evaluations is retained without further refinement.

## Repeated initializations

The separate study uses `--protocol repeat` with element logits at both scales. The large decoder starts at 16 × 10 × 32 with convolution widths 128, 64, 32, 16 and 1. The default seed is 2.

Full repeat runs include SciPy L-BFGS-B evaluations at projection slope 8. Default maximum iteration counts are 80 for large coils and 0 for compact coils. The latter still allows trial evaluations in SciPy. The best objective includes trial points. Pass `--lbfgs 0` to skip refinement entirely or a positive count to override the limit. Short runs skip refinement by default.

## Output conventions

`result.npz` stores the octant density, binary mask and loss trace along with the field evaluation arrays. For plots, transpose the density with the origin at the lower left. `metrics.json` records the protocol and optimization status. Numerical differences between environments can alter the optimization trajectory even at the same seed. Check `optimization.numerical_stop` for early termination.

Copper cells have density ≥ 0.5. A conducting path requires edge-connected cells sharing at least one whole edge with each terminal. A single common node is insufficient. Without a path, binary metrics are null.

The voltage is fitted by least squares on the design grid and held fixed on a finer evaluation grid. Peak and RMS field errors are expressed as percentages of the target field at the ROI pole. Current, voltage and resistance labeled `octant` refer to one octant. Total resistive loss includes all eight octants.

For a connected binary layout, magnetic energy and equivalent inductance use both tangential sheet-current components. Each copper element is divided into 3 × 3 patches. The Neumann kernel uses a regularization radius equal to the radius of a disk with one patch's area. FFT autocorrelation sums the interactions across all eight octants, including mutual coupling. The model excludes return paths, interconnections and supply leads.

The reference current I is the octant current and G is the prescribed gradient.

| Key | Definition | Unit |
|---|---|---|
| `resistance_total_ohm` | Eight times the octant resistance | Ω |
| `inductance_uH` | Equivalent inductance L of the modeled sheet | µH |
| `magnetic_energy_J` | L I² / 2 with L in henries | J |
| `efficiency_mT_m_A` | G / I | mT m⁻¹ A⁻¹ |
| `FoM_T2_m2_J` | (G / I)² / L in SI units | T² m⁻² J⁻¹ |

Run `python -m unittest discover -s tests -p "test_cylinder*.py" -v` for the cylindrical tests. A separate Cartesian double sum checks the FFT calculation on a small mesh for all three axes.

## Method sources

The voltage-driven formulation follows H. Pan et al., *Design of small-scale gradient coils in MRI by using the topology optimization method*, Chinese Physics B 27, 050201 (2018). The decoder draws on S. Hoyer, J. Sohl-Dickstein and S. Greydanus, *Neural reparameterization improves structural optimization* (2019).

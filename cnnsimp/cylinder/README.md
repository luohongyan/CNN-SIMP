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

The reference run uses seed 13. Both protocols inherit the system thread settings. The objective combines the squared field residual with a resistance penalty of weight 100, each normalized to its value at uniform density. Conductivity varies from 5 × 10⁻¹⁵ to 5.99 × 10⁷ S/m with SIMP exponent 5. The nominal copper fraction is 0.10. The projection slope increases from 1 to 2, 4 and 8 at updates 120, 240 and 360. The only optimizer is Adam. Selection uses the lowest finite positive objective at positive conductance among the 480 densities evaluated immediately before each update (indices 0–479).

## Repeated initializations

Use `--protocol repeat` for one run with a different initialization. The default seed for this option is 2. With an explicit seed, both protocols use exactly the same numerical settings. The five cylindrical repeats in Table S3 used seeds 0–4. Keep the axis, mesh and all other parameters fixed. For example, run this from the source directory with Python.

```python
import subprocess
import sys

for seed in range(5):
    subprocess.run([
        sys.executable, "-m", "cnnsimp.cylinder", "--scale", "large",
        "--axis", "x", "--protocol", "repeat", "--seed", str(seed),
        "--out", f"results/large-x-{seed}",
    ], check=True)
```

The reference cylindrical runs used TensorFlow 2.18.0-dev20240703 on a Windows CPU. The installation file pins the stable TensorFlow 2.17.1 distribution. Library versions and thread counts can affect the optimization trajectory.

When a current path nearly disappears, roundoff in the unit-voltage conductance can produce a negative trial value. These trials contribute to the Adam trajectory but cannot be selected. The solver records their zero-based indices in `optimization.excluded_indices`. It stops on a failed numerical solve or a nonfinite objective or adjoint gradient and returns the best eligible iterate so far. If none exists, it raises an error.

## Output conventions

`result.npz` stores the octant density, binary mask and loss trace along with the field evaluation arrays. For plots, transpose the density with the origin at the lower left. `metrics.json` records the protocol and optimization status. Check `optimization.numerical_stop` for early termination.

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

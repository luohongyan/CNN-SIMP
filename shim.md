# Perforated cylindrical shim coils

Run one second-order target per invocation. The examples below use the centered feed and two independent drives, respectively.

```bash
python -m cnnsimp.shim --target x2_minus_y2 --seed 4 --out results/shim-x
python -m cnnsimp.shim --target 2z2_minus_x2_minus_y2 --seed 4 --out results/shim-z
python -m cnnsimp.plot results/shim-x results/shim-z --out results/shims.png
python -m unittest discover -s tests -p "test_shim*.py"
```

## Geometry and terminals

The 64 × 40 octant mesh covers a cylinder of radius 0.50 m and length 1.20 m with four 0.30 m square windows at the equator. The copper sheet is 3 mm thick. Each target has an analytical peak of 10 µT in a spherical ROI of radius 0.15 m. A binary design contains 464 copper cells.

| Target | Feed and ground | Default α | Adam updates |
|---|---|---:|---:|
| `2xy` | First eight edges along the top, right side grounded | 5 | 1000 |
| `xz` | Same as 2xy | 1 | 1000 |
| `yz` | Same as 2xy | 30 | 800 |
| `x2_minus_y2` | Centered top feed, both sides grounded | 30 | 800 |
| `2z2_minus_x2_minus_y2` | Two insulated bands with opposite terminal orientations | 30 | 800 |

For the last target the gap spans 285 to 300 mm axially. The two contacts on each side span 0 to 255 mm and 330 to 600 mm. Each band has an independently fitted voltage. The loss averages the two normalized resistances. Excluding the gap leaves 2,256 admissible cells, so the volume fraction is 464/2256 instead of 464/2320. Both even targets use reflection symmetry in the circumferential direction and retain the 232 highest ranked mirror pairs. The other targets use individual cell ranks.

## Optimization

The decoder averages nodal logits, applies a radius-2 cone filter and standardizes over the admissible cells before the volume-constrained sigmoid. The slope starts at 1 and doubles after 120, 260, 420 and 600 evaluations. Adam uses a learning rate of 0.0006 and a global gradient norm limit of 5.

The default `--protocol main` retains the minimum objective over the final 200 evaluations for the 800-update runs, including a grayness penalty of 0.005 times the mean of 4ρ(1−ρ). For the 1000-update runs the penalty is zero. At slope 16, xz uses the lowest objective and 2xy uses the lowest power among fully connected designs below the OC-SIMP peak error of 0.6101459%. At slope 16 the 2xy candidates include every new objective minimum, every tenth iterate and the last iterate. The program selects within one run. If no eligible candidate exists, the final evaluation is saved with the label `final_no_eligible_candidate`.

Use `--protocol common` for 800 updates at α = 30 with the grayness penalty for every target. The repeated-initialization comparison (`--protocol repeat`) uses the same settings and selection rule as the main design for each harmonic. Specify `--seed` for each run. Table S3 used seeds 5–9. The reference designs used seed 3 for 2xy and 4 for the other harmonics. Use `--alpha` to override the weight outside the common comparison. The two-step `--smoke` run checks execution only. Explicit `--steps` overrides the update count.

## Outputs

The fitted voltages use a 257-point grid and stay fixed for the 925-point field evaluation. Peak and RMS residuals are normalized by the maximum sampled target magnitude. The peak-to-peak error uses the sampled target range. Four-neighbor copper connectivity requires contact along an edge at each terminal. A disconnected band withholds the field and power scores. Power sums all eight octants, excluding leads and interconnections.

`metrics.json` records the selected zero-based iteration and electrical metrics. The dual-drive model reports separate signed currents and voltages. `result.npz` stores the selected density, binary layout and admissible mask in [arc, z] order, together with the objective trace and evaluation arrays. Use separate output directories for different runs.

# CNN-SIMP for MRI coil design

**CNN-SIMP** optimizes the copper layout of gradient and shim coils on a prescribed surface. Each run starts from a random latent vector and an untrained convolutional decoder. The physics objective updates both the vector and the decoder weights. No dataset, pretrained model or winding template is required.

It contains the CNN-SIMP implementation and numerical examples.

## Download the code

**[Download the CNN-SIMP source archive](https://github.com/luohongyan/CNN-SIMP/raw/refs/heads/main/CNN-SIMP.zip)** and extract it. The enclosed `CNN-SIMP` folder contains the Python modules, setup files, geometry guides and tests. If you use GitHub’s **Code → Download ZIP**, extract the enclosed `CNN-SIMP.zip` as well.

An [installable Python wheel](https://github.com/luohongyan/CNN-SIMP/raw/refs/heads/main/cnnsimp-0.1.0-py3-none-any.whl) is also available. Use the source archive for the complete examples and tests.

## Quick start

Use **Python 3.11**. Run the following commands from the extracted `CNN-SIMP` folder. Create a clean environment with `python -m venv .venv`, then activate it using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS.

```bash
python -m pip install -r requirements.txt
python -m cnnsimp.breast --smoke --out results/check
python -m cnnsimp.plot results/check
```

Open `results/check/layout.png` to check the plotting pipeline. The two-step smoke test often produces disconnected copper. Omit `--smoke` to optimize a design. Use a different output directory for each run to preserve earlier results.

Only NumPy and SciPy are needed for the breast example. From the extracted folder, for a lightweight installation with plotting, use `python -m pip install ".[plot]"` in place of the full requirements. The cylinder and shim decoders also require TensorFlow.

## Run a design

| Example | Design grid | Nominal copper budget | Available targets |
| --- | --- | --- | --- |
| [Cylindrical gradient](cylinder.md) | 128 × 80 | 10% | Compact and large cylinders, x, y and z gradients |
| [Perforated cylindrical shim](shim.md) | 64 × 40 | 20% of admissible elements | 2xy, xz, yz, x² − y², 2z² − x² − y² |
| [Bilateral breast gradient](breast.md) | 64 × 48 | 25% by area | Local transverse gradient |

```bash
python -m cnnsimp.cylinder --scale compact --axis x --seed 2 --out results/compact-x
python -m cnnsimp.shim --target 2xy --seed 0 --out results/shim
python -m cnnsimp.breast --seed 0 --out results/breast
python -m cnnsimp.plot results/compact-x results/shim results/breast --out results/layouts.png
```

For a large axial gradient, run `python -m cnnsimp.cylinder --scale large --axis z --seed 2 --out results/large-z`. Each command accepts `--help` for its full settings. The linked example guides explain the boundary conditions, optimization schedules, symmetry operations and error definitions.

## From density to a coil layout

1. The decoder maps the latent vector to a spatial field. Filtering and volume projection impose the prescribed copper budget on the continuous design. The order of these operations depends on the geometry.
2. A finite-element solver computes the voltage and surface current. A Biot–Savart operator evaluates the axial magnetic field in the region of interest. A least-squares fit sets the field amplitude.
3. An analytical adjoint differentiates the normalized field and resistance objective. Backpropagation through the density mapping and the decoder supplies the parameter gradients.
4. The final evaluation converts the density to a binary layout, checks which copper components span the terminals and, when connected, solves the conduction problem again. The cylinder uses a 0.5 threshold. The shim and cup examples rank elements to meet their discrete count or area budgets.

## Inspect the results

Each run writes `metrics.json` and `result.npz`. The JSON file records run settings, connectivity and available field and electrical metrics. The archive contains the density, binary mask and geometry-specific evaluation arrays.

```python
import numpy as np

with np.load("results/compact-x/result.npz", allow_pickle=False) as result:
    density = result["density"]
    copper = result["binary"].astype(bool)
    print(density.shape, copper.sum())
```


## Tests

After installing the full requirements, run the numerical checks from the extracted `CNN-SIMP` folder.

```bash
python -m unittest discover -s tests -v
```

The tests check the physics and density mappings on small problems. They run independently of the full optimization examples.

## Method background

- Pan et al. [Design of small-scale gradient coils in magnetic resonance imaging by using the topology optimization method](https://doi.org/10.1088/1674-1056/27/5/050201). *Chinese Physics B* 27, 050201 (2018).
- Hoyer, Sohl-Dickstein and Greydanus. [Neural reparameterization improves structural optimization](https://arxiv.org/abs/1909.04240). arXiv:1909.04240 (2019).

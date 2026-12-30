# CNN-SIMP for MRI coil design

**CNN-SIMP** optimizes the copper layout of gradient and shim coils on a prescribed surface. Each run starts from a random latent vector and an untrained convolutional decoder. The physics objective updates both the vector and the decoder weights. No dataset, pretrained model or winding template is required.

Version 0.3.0 uses Adam throughout. For each target, the reference and repeat runs use the same decoder and update schedule. The source includes English and Chinese comments in the [cylinder network](cnnsimp/cylinder/network.py), [shim network](cnnsimp/shim/network.py) and [breast decoder](cnnsimp/breast/decoder.py).

## Download the code

Run the examples from a clone of this repository or extract the [source archive](CNN-SIMP.zip). An [installable wheel](cnnsimp-0.3.0-py3-none-any.whl) is available for Python environments with the required dependencies.

## Quick start

Use **Python 3.11**. Run the following commands from the source directory. Create a clean environment with `python -m venv .venv`, then activate it using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS.

```bash
python -m pip install -r requirements.txt
python -m cnnsimp.breast --smoke --out results/check
python -m cnnsimp.plot results/check
```

Open `results/check/layout.png` to check the plotting pipeline. The two-step smoke test often produces disconnected copper. Omit `--smoke` to optimize a design. Use a different output directory for each run to preserve earlier results.

Only NumPy and SciPy are needed for the breast example. For a lightweight installation with plotting, use `python -m pip install ".[plot]"` in place of the full requirements. The cylinder and shim decoders also require TensorFlow.

## Run a design

| Example | Design grid | Nominal copper budget | Available targets |
| --- | --- | --- | --- |
| [Cylindrical gradient](cnnsimp/cylinder/README.md) | 128 × 80 | 10% | Compact and large cylinders, x, y and z gradients |
| [Perforated cylindrical shim](cnnsimp/shim/README.md) | 64 × 40 | 464 copper cells | 2xy, xz, yz, x² − y², 2z² − x² − y² |
| [Bilateral breast gradient](cnnsimp/breast/README.md) | 64 × 48 | 25% by area | Local transverse gradient |

```bash
python -m cnnsimp.cylinder --scale compact --axis x --out results/compact-x
python -m cnnsimp.shim --target 2xy --seed 3 --out results/shim
python -m cnnsimp.breast --seed 0 --out results/breast
python -m cnnsimp.plot results/compact-x results/shim results/breast --out results/layouts.png
```

For a large axial gradient, run `python -m cnnsimp.cylinder --scale large --axis z --out results/large-z`. Each command accepts `--help` for its full settings. The linked example guides explain the boundary conditions, optimization schedules, symmetry operations and error definitions.

The cylindrical and shim examples use the main comparison settings by default. For a different initialization, use `--protocol repeat` with an explicit `--seed`. The breast example takes `--seed` directly. Examples of the revised terminal and conductance models are shown below.

```bash
python -m cnnsimp.shim --target x2_minus_y2 --seed 4 --out results/shim-x
python -m cnnsimp.shim --target 2z2_minus_x2_minus_y2 --seed 4 --out results/shim-z
python -m cnnsimp.breast --conductance joule --out results/breast-joule
```

## From density to a coil layout

1. The decoder maps the latent vector to a spatial field. Filtering and volume projection impose the prescribed copper budget on the continuous design. The order of these operations depends on the geometry.
2. A finite-element solver computes the voltage and surface current. A Biot–Savart operator evaluates the axial magnetic field in the region of interest. A least-squares fit determines the excitation, with independent voltages for the two insulated bands in the axial second-order shim.
3. An analytical adjoint differentiates the normalized field and resistance objective. Backpropagation through the density mapping and the decoder supplies the parameter gradients.
4. The final evaluation converts the density to a binary layout, checks which copper components span the terminals and, when connected, solves the conduction problem again. A terminal contact must span a mesh edge. The cylinder uses a 0.5 threshold. The shim and cup examples rank elements to meet their discrete count or area budgets.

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

After installing the full requirements, run the numerical checks from the source directory.

```bash
python -m unittest discover -s tests -v
```

The tests cover field calculations, density mappings and Adam iterate selection on small meshes. They include a direct check of the cylindrical inductance integral. Optimization trajectories can vary with numerical libraries and thread settings.

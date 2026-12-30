"""Command line entry point for cylindrical gradient design."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path


def settings(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m cnnsimp.cylinder", description=__doc__
    )
    parser.add_argument("--scale", choices=["compact", "large"], default="compact")
    parser.add_argument(
        "--protocol", choices=["main", "repeat"], default="main",
        help="Reference run or one independent initialization with the same Adam settings.",
    )
    parser.add_argument("--axis", choices=list("xyz"), default="x")
    parser.add_argument(
        "--steps", type=int, help="Adam iterations (default 480, smoke 2)"
    )
    parser.add_argument(
        "--seed", type=int, help="Random initialization (main 13, repeat 2)"
    )
    parser.add_argument("--out", type=Path, default=Path("results/cylinder"))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a small grid and a reduced decoder for a short test.",
    )
    parser.add_argument(
        "--alpha", type=float, default=100.0, help="Resistance weight (default 100)"
    )
    parser.add_argument("--volume-fraction", type=float, default=0.1)
    parser.add_argument(
        "--filter-radius",
        type=float,
        default=2.0,
        help="Cone radius in elements (default 2)",
    )
    parser.add_argument(
        "--learning-rate", type=float, help="Default 0.001 compact or 0.01 large"
    )
    args = parser.parse_args(argv)
    if args.seed is None:
        args.seed = 13 if args.protocol == "main" else 2
    large = args.scale == "large"
    if args.steps is None:
        args.steps = 2 if args.smoke else 480
    if args.steps < 1 or not 0 <= args.seed < 2**31 - 7:
        parser.error("Use positive steps and a nonnegative seed below 2147483641.")
    if args.learning_rate is None:
        args.learning_rate = 0.01 if large else 0.001
    if not 0 < args.volume_fraction < 1 or not all(
        math.isfinite(v) and v > 0 for v in (args.filter_radius, args.learning_rate)
    ):
        parser.error(
            "Volume fraction must be in (0,1), and radius and learning rate must be positive and finite."
        )
    if not math.isfinite(args.alpha) or args.alpha < 0:
        parser.error("Resistance weight must be finite and nonnegative.")
    # Both protocols use the same network for a given scale and axis.
    # 给定线圈尺度和梯度方向后，主实验与重复实验使用相同的网络。
    args.decoder = "nodal" if large else "element"
    if args.smoke:
        args.nl, args.nz, args.channels, args.fit_grid, args.eval_grid = 32, 16, 4, 7, 9
    else:
        args.nl, args.nz, args.fit_grid, args.eval_grid = 128, 80, 13, 17
        args.channels = 24 if large else (40 if args.axis == "z" else 16)
    return args


def main():
    args = settings()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import scipy
    import tensorflow as tf
    from .physics import GEOMETRIES, Problem
    from .network import optimize

    args.out.mkdir(parents=True, exist_ok=True)
    geometry = GEOMETRIES[args.scale]
    problem = Problem(
        args.axis,
        geometry,
        args.nl,
        args.nz,
        args.fit_grid,
        args.alpha,
        args.volume_fraction,
    )
    rho, history, optimization = optimize(problem, args)
    # Threshold the selected continuous design before checking terminal contact.
    # 将选出的连续密度场二值化后，再检查铜区域与端子的接触情况。
    binary = (rho >= 0.5).astype(np.float64)
    count, fraction = problem.connectivity(binary)
    metrics = dict(
        settings={k: v for k, v in vars(args).items() if k != "out"},
        versions=dict(
            numpy=np.__version__, scipy=scipy.__version__, tensorflow=tf.__version__
        ),
        geometry=asdict(geometry),
        optimization=optimization,
        fit_points=len(problem.roi),
        components=count,
        connected_copper_fraction=fraction,
        binary_volume_fraction=float(binary.mean()),
        binary=None,
    )
    arrays = dict(
        density=rho,
        binary=binary.astype(np.uint8),
        losses=np.array([v for _, v in history]),
    )
    metrics["continuous"], fields = problem.metrics(rho, args.eval_grid)
    arrays.update(
        points_m=fields["points_m"],
        target_T=fields["target_T"],
        continuous_field_T=fields["field_T"],
    )
    if fraction > 0:
        metrics["binary"], fields = problem.metrics(binary, args.eval_grid, electrical=True)
        arrays["binary_field_T"] = fields["field_T"]
    summary = json.dumps(metrics, indent=2, allow_nan=False)
    np.savez_compressed(args.out / "result.npz", **arrays)
    (args.out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

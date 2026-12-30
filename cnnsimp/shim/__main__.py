"""Run a single shim target and save its raw design and evaluation."""
import argparse
import json
import math
import os
from pathlib import Path


def main():
    # Limit thread oversubscription for the repeated small sparse CPU solves.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    from .physics import PEAK, TARGETS, Problem

    parser = argparse.ArgumentParser(description="Optimize a perforated cylindrical shim coil.")
    parser.add_argument("--target", choices=TARGETS, default="2xy", help="Second-order harmonic")
    parser.add_argument("--protocol", choices=("main", "repeat", "common"), default="main")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, help="Number of forward evaluations (default 800 or 1000)")
    parser.add_argument("--smoke", action="store_true", help="Default to two evaluations")
    parser.add_argument("--alpha", type=float, help="Override normalized resistance weight")
    parser.add_argument("--out", type=Path, default=Path("results/shim"))
    args = parser.parse_args()
    from .network import optimize, settings
    if args.protocol == "common":
        if args.alpha not in (None, 30):
            parser.error("The common-weight comparison uses alpha 30.")
        args.alpha = 30.
    if args.steps is None:
        args.steps = 2 if args.smoke else settings(args.target, args.protocol)[0]
    if args.steps < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive steps and a seed in [0, 2^32).")
    if args.alpha is not None and not (math.isfinite(args.alpha) and args.alpha >= 0):
        parser.error("alpha must be finite and nonnegative.")

    import scipy
    import tensorflow as tf

    problem = Problem(args.target, args.alpha)
    density, history, selected, rule, weight = optimize(problem, args.steps, args.seed, args.protocol)
    binary = problem.discretize(density)
    metrics, arrays = problem.evaluate_binary(binary)
    metrics["versions"] = dict(numpy=np.__version__, scipy=scipy.__version__,
                               tensorflow=tf.__version__)
    metrics.update(target=args.target, seed=args.seed, steps=args.steps, alpha=problem.alpha,
                   analytic_peak_uT=1e6*PEAK, volume_fraction=problem.vf, objective=float(history[selected]),
                   protocol=args.protocol, selected_iteration=selected, selection=rule,
                   grayness_weight=weight)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "result.npz", density=density, binary=binary,
                        allowed=problem.allowed, loss=history, **arrays)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

"""Run the bilateral gradient coil example."""
import argparse
import json
from pathlib import Path

from .design import run


def main():
    parser = argparse.ArgumentParser(
        description="Optimize a bilateral quarter-cup design with CNN-SIMP."
    )
    parser.add_argument(
        "--steps", type=int, help="Adam steps (default 520, or 2 with --smoke)"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Nonnegative initialization seed (default 0)"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/breast"), help="Output directory"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Default to a two-step execution check"
    )
    parser.add_argument(
        "--conductance", choices=("global", "joule"), default="global",
        help="Use the main global FEM estimate or the local Joule-loss sensitivity test",
    )
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (2 if args.smoke else 520)
    if steps < 1 or args.seed < 0:
        parser.error("Use a positive step count and a nonnegative seed")
    report = run(args.out, steps, args.seed, conductance=args.conductance)
    print(json.dumps(report["binary"], indent=2))
    if report["intermediate_state_warnings"]:
        print("Warning: nonpositive intermediate resistances recorded in metrics.json")
    print(f"Saved {args.out / 'result.npz'} and {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()

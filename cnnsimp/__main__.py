"""Show the available examples without importing optional dependencies."""


def main():
    print("""CNN-SIMP | MRI coil topology optimization

Examples
  python -m cnnsimp.cylinder --scale compact --axis x --out results/compact-x
  python -m cnnsimp.shim --target 2xy --out results/shim
  python -m cnnsimp.breast --out results/breast

Add --smoke for a short execution check or --help for solver settings.
Preview an existing result with python -m cnnsimp.plot results/breast
""")


if __name__ == "__main__":
    main()

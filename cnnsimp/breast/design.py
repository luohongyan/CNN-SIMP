"""Area-constrained inverse design and calibration for the bilateral coil."""
import json
from pathlib import Path

import numpy as np
import scipy

from .decoder import Adam, HoyerDecoder
from .mapping import (
    area_binary,
    area_project,
    area_projection_pullback,
    build_filter,
    normalized_area_weights,
    source_ground_connectivity,
)
from .physics import BreastProblem, GX, T, VF


def optimize(problem, steps, seed):
    """Use the last evaluated density, before the final Adam update."""
    if steps < 1:
        raise ValueError("steps must be positive")
    shape = problem.np_, problem.nt
    decoder = HoyerDecoder(*shape, seed=seed)
    hf, hs = build_filter(*shape)
    weights = normalized_area_weights(problem).reshape(shape)
    optimizer = Adam(decoder.params, lr=0.02)
    # Normalize both objective terms on the uniform starting material.
    # 用均匀密度下的场误差项和电阻项分别归一化。
    _, _, initial = problem.evaluate(np.full(problem.ne, VF), want_grad=False)
    problem.init_norm = initial["phi"], initial["R"]
    warnings = []
    history = []
    for i in range(steps):
        beta = min(2.0 ** (i // 80), 32.0)
        optimizer.lr = 0.02 / np.sqrt(beta)
        logits = ((hf @ decoder.forward().ravel()) / hs).reshape(shape)
        rho = area_project(logits * beta, VF, weights)
        f, g, state = problem.evaluate(rho.ravel())
        if not (np.isfinite(f) and np.all(np.isfinite(g)) and np.isfinite(state["R"])):
            raise FloatingPointError(f"Nonfinite FEM state or adjoint at iteration {i}")
        if state["R"] <= 0:
            # Retain the original update rule and disclose ill-conditioned states.
            warnings.append(dict(iteration=i, resistance_subdomain_Ohm=float(state["R"])))
        area = float(weights.ravel() @ rho.ravel())
        if abs(area - VF) > 1e-10:
            raise ArithmeticError("Copper area constraint failed")
        gz = area_projection_pullback(g.reshape(shape), rho, weights)
        # Reverse the filter by dividing by the row sums first, then applying the symmetric kernel.
        # 滤波反向传播时先除以各行的权重和，再应用对称滤波核。
        grads = decoder.backward((hf @ ((gz * beta).ravel() / hs)).reshape(shape))
        norm = np.sqrt(sum(np.sum(v * v) for v in grads.values()))
        if not np.isfinite(norm):
            raise FloatingPointError(f"Nonfinite network gradient at iteration {i}")
        if norm > 10.0:
            for key in grads:
                grads[key] *= 10.0 / norm
        optimizer.step(decoder.params, grads)
        if i % 40 == 0 or i == steps - 1:
            history.append(
                dict(
                    iteration=i,
                    beta=beta,
                    objective=float(f),
                    area_fraction=area,
                    resistance_subdomain_Ohm=float(state["R"]),
                )
            )
    return rho, history, warnings


def calibrate(problem, density, *, binary):
    """Fit a single voltage amplitude across the symmetry-reduced ROI."""
    rho = density.ravel()
    weights = normalized_area_weights(problem)
    report = source_ground_connectivity(problem, density)
    report.update(
        physical_area_fraction=float(weights @ rho),
        area_weighted_grayness=float(4.0 * (weights @ (rho * (1.0 - rho)))),
        field_error_percent=None,
        rms_error_percent=None,
        current_A=None,
        full_coil_resistance_mohm=None,
        full_coil_power_W=None,
        fitted_subdomain_voltage_V=None,
        valid=False,
        invalid_reasons=[],
    )
    reasons = report["invalid_reasons"]
    if binary:
        if not report["source_ground_connected"]:
            reasons.append("No edge-connected terminal path")
            return report, None
        if report["components_at_0p5"] != 1:
            reasons.append("Multiple copper components")
    try:
        _, _, state = problem.evaluate(rho, want_grad=False)
    except FloatingPointError as exc:
        reasons.append(str(exc))
        return report, None
    predicted = state["Vin"] * state["Bz"]
    current = abs(float(state["current"]))
    resistance = 8.0 * float(state["R"])
    power = current**2 * resistance
    if not np.isfinite([power, resistance, current]).all() or resistance <= 0 or power <= 0:
        reasons.append("Nonphysical electrical state")
        return report, None
    residual = (predicted - problem.Bzobj) / np.max(np.abs(problem.Bzobj))
    report.update(
        field_error_percent=float(100.0 * np.max(np.abs(residual))),
        rms_error_percent=float(100.0 * np.sqrt(np.mean(residual**2))),
        current_A=current,
        full_coil_resistance_mohm=1e3 * resistance,
        full_coil_power_W=power,
        fitted_subdomain_voltage_V=float(state["Vin"]),
        valid=not reasons,
    )
    return report, predicted


def run(out, steps=520, seed=0, *, conductance="global"):
    """Write solution arrays and diagnostics, including rejected binary designs."""
    problem = BreastProblem(conductance=conductance)
    density, history, warnings = optimize(problem, steps, seed)
    binary = area_binary(problem, density)
    weights = normalized_area_weights(problem)
    if abs(float(weights @ binary.ravel()) - VF) > 0.5 * weights.max() + 1e-12:
        raise ArithmeticError("Binary copper area exceeds discretization tolerance")
    arrays = dict(
        density=density,
        binary=binary,
        area_m2=problem.A_e.reshape(density.shape),
        roi_m=problem.roi,
        target_T=problem.Bzobj,
    )
    metrics = dict(
        architecture="Small",
        conductance=conductance,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__),
        seed=seed,
        steps=steps,
        target_area_fraction=VF,
        target_gradient_mTm=1e3 * GX,
        thickness_mm=1e3 * T,
        history=history,
        intermediate_state_warnings=warnings,
    )
    for name, layout in (("continuous", density), ("binary", binary)):
        metrics[name], field = calibrate(problem, layout, binary=name == "binary")
        if field is not None:
            arrays[f"{name}_field_T"] = field
    metrics["valid"] = metrics["binary"]["valid"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "result.npz", **arrays)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics

"""Logit filtering, exact copper-area projection and binary extraction."""
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import label

from .physics import BreastProblem, VF


def build_filter(nt, nz, rmin=1.8):
    idx = np.arange(nt * nz).reshape(nt, nz)
    R = int(np.ceil(rmin))
    rows = []
    cols = []
    vals = []
    for i in range(nt):
        for j in range(nz):
            e = idx[i, j]
            for di in range(-R, R + 1):
                for dj in range(-R, R + 1):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < nt and 0 <= jj < nz:
                        w = rmin - np.hypot(di, dj)
                        if w > 0:
                            rows.append(e)
                            cols.append(idx[ii, jj])
                            vals.append(w)
    Hf = sp.csr_matrix((vals, (rows, cols)), shape=(nt * nz, nt * nz))
    Hs = np.array(Hf.sum(1)).ravel()
    return Hf, Hs


def normalized_area_weights(problem: BreastProblem) -> np.ndarray:
    # Cells near the pole cover less surface area than those near the rim.
    # 靠近极点的单元比靠近杯口的单元面积小，因此按实际面积加权。
    areas = np.asarray(problem.A_e, dtype=float)
    return areas / areas.sum()


def area_project(logits: np.ndarray, target: float, area_weights: np.ndarray) -> np.ndarray:
    """Sigmoid projection satisfying the physical-area copper budget."""
    shape = np.asarray(logits).shape
    z = np.asarray(logits, dtype=float).ravel()
    w = np.asarray(area_weights, dtype=float).ravel()
    if not 0.0 < target < 1.0:
        raise ValueError("Expected a copper fraction strictly between zero and one")
    limit = float(np.max(np.abs(z))) + 40.0
    # A single shift sets the copper fraction over the entire quarter cup.
    # 用同一个平移量约束整个四分之一杯面上的铜面积占比。
    low, high = -limit, limit
    for _ in range(64):
        shift = 0.5 * (low + high)
        rho = 1.0 / (1.0 + np.exp(-np.clip(z + shift, -60.0, 60.0)))
        if float(w @ rho) > target:
            high = shift
        else:
            low = shift
    shift = 0.5 * (low + high)
    rho = 1.0 / (1.0 + np.exp(-np.clip(z + shift, -60.0, 60.0)))
    return rho.reshape(shape)


def area_projection_pullback(
    gradient: np.ndarray, density: np.ndarray, area_weights: np.ndarray
) -> np.ndarray:
    """Differentiate through the implicit exact-area projection threshold."""
    g = np.asarray(gradient, dtype=float).ravel()
    rho = np.asarray(density, dtype=float).ravel()
    w = np.asarray(area_weights, dtype=float).ravel()
    slope = rho * (1.0 - rho)
    # The correction accounts for the shift needed to keep the copper area fixed.
    # 校正项计入了保持铜面积不变所需的平移量变化。
    denominator = float(w @ slope)
    coupling = float(g @ slope)
    result = slope * (g - w * coupling / max(denominator, 1e-30))
    return result.reshape(np.asarray(density).shape)


def area_binary(
    problem: BreastProblem, density: np.ndarray, target: float = VF
) -> np.ndarray:
    """Select high-density cells until their cumulative physical area is closest."""
    rho = np.asarray(density, dtype=float).ravel()
    areas = np.asarray(problem.A_e, dtype=float)
    target_area = target * float(areas.sum())
    order = np.argsort(-rho, kind="stable")
    cumulative = np.cumsum(areas[order])
    count = int(np.argmin(np.abs(cumulative - target_area))) + 1
    binary = np.zeros_like(rho)
    binary[order[:count]] = 1.0
    return binary.reshape(np.asarray(density).shape)


def source_ground_connectivity(problem: BreastProblem, density: np.ndarray) -> dict:
    """Count a contact only when a copper cell shares a full terminal edge."""
    mask = np.asarray(density) >= 0.5
    components, number = label(
        mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    )

    def edge_contacts(nodes):
        # Adjacent corner nodes on the same terminal define a contact edge.
        # 单元的两个相邻角点落在同一端子上才构成边接触。
        contact = np.isin(problem.elem, nodes)
        edges = contact & np.roll(contact, 1, axis=1)
        return edges.any(axis=1).reshape(mask.shape)

    source = edge_contacts(problem.D1)
    ground = edge_contacts(problem.D2)
    source_labels = set(np.unique(components[source & mask])) - {0}
    ground_labels = set(np.unique(components[ground & mask])) - {0}

    spanning = np.isin(components, list(source_labels & ground_labels))
    areas = problem.A_e.reshape(mask.shape)
    connected_area = areas[spanning].sum()
    return dict(
        components_at_0p5=int(number),
        source_ground_connected=bool(source_labels & ground_labels),
        connected_copper_fraction=float(connected_area / areas[mask].sum())
        if mask.any()
        else 0.0,
    )

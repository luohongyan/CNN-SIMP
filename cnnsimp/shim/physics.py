"""Voltage-driven surface FEM, reflected Biot-Savart operator and adjoint.

All physical quantities use SI units. The first array index follows arc length,
the second axial position, in the positive octant of the cylindrical surface.
"""
from itertools import product

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu, spsolve
from functools import cached_property


NL, NZ = 64, 40
RADIUS, HEIGHT, ROI_RADIUS = 0.50, 1.20, 0.15
DL, DZ = np.pi * RADIUS / (2 * NL), HEIGHT / (2 * NZ)
THICKNESS, VF, PEAK = 0.003, 0.20, 10e-6
COPPER, BACKGROUND, PENALTY = 5.99e7, 5e-15, 5.
SOURCE_END = NL // 8
CENTERED = 'x2_minus_y2'
TWO_BANDS = '2z2_minus_x2_minus_y2'
BUDGET = 464

# Current reflection signs for x, y and z, followed by resistance weight.
# Bz is an axial-vector component, reversing the first two field parities.
TARGETS = {
    "2xy": ((1, 1, 1), 5.0),
    "xz": ((1, -1, -1), 1.0),
    "yz": ((-1, 1, -1), 30.0),
    "x2_minus_y2": ((-1, -1, 1), 30.0),
    "2z2_minus_x2_minus_y2": ((-1, -1, 1), 30.0),
}


def target_field(name, points):
    """Analytical peak magnitude is 10 microtesla over the ROI ball."""
    x, y, z = points.T
    r2 = ROI_RADIUS**2
    fields = {
        "2xy": 2*x*y/r2,
        "xz": 2*x*z/r2,
        "yz": 2*y*z/r2,
        "x2_minus_y2": (x*x-y*y)/r2,
        "2z2_minus_x2_minus_y2": (2*z*z-x*x-y*y)/(2*r2),
    }
    return PEAK * fields[name]


def roi_points(n):
    axis = np.linspace(-ROI_RADIUS, ROI_RADIUS, n)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return points[np.linalg.norm(points, axis=1) <= ROI_RADIUS + 1e-12]


def design_mask():
    """Exclude the half-window centered on the diagonal at the equator."""
    arc = (np.arange(NL) + 0.5) * DL
    z = (np.arange(NZ) + 0.5) * DZ
    return ~((np.abs(arc[:, None] - np.pi * RADIUS / 4) <= 0.15) & (z <= 0.15))


def discretize(density, allowed, symmetric=False):
    """Keep the highest ranked designable cells, with deterministic tie breaking."""
    if symmetric:
        half = np.zeros_like(allowed[:NL//2])
        indices = np.flatnonzero(allowed[:NL//2])
        order = np.argsort(-density[:NL//2].ravel()[indices], kind="stable")
        half.flat[indices[order[:BUDGET//2]]] = True
        return np.vstack((half, half[::-1]))
    indices = np.flatnonzero(allowed)
    rank = np.argsort(density.ravel()[indices], kind="stable")[::-1]
    binary = np.zeros_like(allowed, dtype=bool)
    binary.flat[indices[rank[:round(VF * len(indices))]]] = True
    return binary


def connectivity(binary):
    """Four-neighbour copper components with edge contact at both terminals."""
    labels, count = ndimage.label(binary)
    source = set(labels[:SOURCE_END, -1])
    ground = set(labels[-1, :])
    connected = list((source & ground) - {0})
    fraction = np.isin(labels, connected).sum() / max(1, binary.sum())
    return dict(component_count=int(count), source_ground_connected=bool(connected),
                source_ground_copper_fraction=float(fraction))


def coupling(points, signs):
    """Map circumferential sheet currents in one octant to full-cylinder Bz."""
    s, z = np.meshgrid(np.linspace(0, NL*DL, NL+1), np.linspace(0, NZ*DZ, NZ+1),
                       indexing="ij")
    def centers(a):
        corners = np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]), axis=-1)
        return corners.reshape(-1, 4).mean(axis=1)

    theta = centers(s) / RADIUS
    c, t = np.cos(theta), np.sin(theta)
    x0, y0, z0 = RADIUS*c, RADIUS*t, centers(z)
    field = np.zeros((len(points), NL*NZ))
    for sx, sy, sz in product((1, -1), repeat=3):
        sign = np.prod([w for w, a in zip(signs, (sx, sy, sz)) if a < 0])
        rx = points[:, 0:1] - sx*x0
        ry = points[:, 1:2] - sy*y0
        rz = points[:, 2:3] - sz*z0
        field += (-sign*sx*t*ry - sign*sy*c*rx)/(rx**2 + ry**2 + rz**2)**1.5
    return field * (1e-7 * (DL*DZ))


def stiffness():
    """Unit sheet conductance Q4 stiffness by 2 x 2 Gauss quadrature."""
    k = np.zeros((4, 4))
    g = 1 / np.sqrt(3.0)
    for u, v in ((-g, -g), (g, -g), (g, g), (-g, g)):
        ds = 0.25 * np.array([v-1, 1-v, 1+v, -1-v]) * (2 / DL)
        dz = 0.25 * np.array([u-1, -1-u, 1+u, 1-u]) * (2 / DZ)
        b = np.stack((ds, dz))
        k += (b.T @ b) * ((DL/2) * (DZ/2))
    return k


class Problem:
    """Optimize field residual plus resistance, both scaled at uniform density."""

    def __init__(self, name, alpha=None):
        self.name = name
        self.signs, default_alpha = TARGETS[name]
        self.alpha = default_alpha if alpha is None else alpha
        self.allowed = design_mask()
        self.symmetric = name in (CENTERED, TWO_BANDS)
        if name == TWO_BANDS:
            # Leave one axial row insulating so the two bands can be driven independently.
            # 沿轴向留出一排绝缘单元，使两条导体带可独立供电。
            self.allowed[:, 19] = False
        self.vf = float(BUDGET / self.allowed.sum())
        points = roi_points(9)
        self.target = target_field(name, points)
        self.field_matrix = coupling(points, self.signs)
        self.ke = stiffness()
        self.ds = np.array([-1., 1., 1., -1.]) / (2 * DL)
        nodes = np.arange((NL+1)*(NZ+1)).reshape(NL+1, NZ+1)
        self.elements = np.stack((nodes[:-1, :-1], nodes[1:, :-1],
                                  nodes[1:, 1:], nodes[:-1, 1:]), axis=-1).reshape(-1, 4)
        if self.symmetric:
            if name == CENTERED:
                self.bands = [(self.allowed, nodes[28:37, -1], np.r_[nodes[0], nodes[-1]])]
            else:
                z = np.arange(NZ)
                self.bands = [
                    (self.allowed & (z < 19), nodes[0, :18], nodes[-1, :18]),
                    (self.allowed & (z >= 20), nodes[-1, 22:], nodes[0, 22:]),
                ]
            residual, self.q0, *_ = self.solve_bands(self.allowed * self.vf)
            self.phi0 = .5 * (residual @ residual)
            return
        self.rows = np.repeat(self.elements, 4, axis=1).ravel()
        self.cols = np.tile(self.elements, (1, 4)).ravel()
        source = nodes[:SOURCE_END+1, -1]
        self.fixed = np.union1d(source, nodes[-1])
        self.free = np.setdiff1d(nodes.ravel(), self.fixed)
        self.bc = np.zeros(nodes.size)
        self.bc[source] = 1.
        *_, self.phi0, self.r0 = self.solve(VF * self.allowed)

    def solve(self, density):
        """Solve unit voltage, then fit the signed voltage on the coarse ROI."""
        conductance = THICKNESS * (BACKGROUND + (COPPER - BACKGROUND)*density.ravel()**PENALTY)
        entries = (conductance[:, None] * self.ke.ravel()).ravel()
        matrix = sparse.csr_matrix((entries, (self.rows, self.cols)),
                                   shape=(self.bc.size, self.bc.size))
        free_rows = matrix[self.free]
        kff = free_rows[:, self.free].tocsc()
        voltage = self.bc.copy()
        rhs = -free_rows[:, self.fixed] @ voltage[self.fixed]
        voltage[self.free] = spsolve(kff, rhs)
        # The signed voltage fit absorbs the choice of current polarity.
        sheet = conductance * (voltage[self.elements] @ self.ds)
        bz = self.field_matrix @ sheet
        cross, norm2 = bz @ self.target, bz @ bz
        power = voltage @ (matrix @ voltage)
        if not (norm2 > 0 and power > 0):
            raise ArithmeticError("Degenerate field or nonpositive conductance.")
        amplitude = cross / norm2
        phi = 0.5 * (self.target @ self.target - cross**2 / norm2)
        return matrix, kff, voltage, conductance, sheet, bz, amplitude, phi, 1. / power

    def objective(self, density):
        """Compute normalized loss and derivative w.r.t. each physical density."""
        if self.symmetric:
            return self.band_objective(density)
        matrix, kff, v, sigma, _, bz, amp, phi, r = self.solve(density)
        vn = v[self.elements]
        derivative = PENALTY*(COPPER - BACKGROUND)*density.ravel()**(PENALTY-1)
        residual = (amp*bz - self.target) * amp
        q = 1 / r
        field_coeff = (residual @ self.field_matrix) * sigma
        dphi = np.zeros_like(v)
        np.add.at(dphi, self.elements, field_coeff[:, None] * self.ds)
        dv = dphi/self.phi0 + self.alpha*((-2.0*(matrix @ v)/q**2)/self.r0)
        adjoint = np.zeros_like(v)
        adjoint[self.free] = spsolve(kff, -dv[self.free])

        explicit = self.field_matrix * (THICKNESS*derivative*(vn @ self.ds))[None, :]
        dfield = (residual @ explicit) / self.phi0
        dq = THICKNESS*derivative*np.einsum("ea,ab,eb->e", vn, self.ke, vn)
        dr = (-1.0/q**2)*dq/self.r0
        indirect = THICKNESS*derivative*np.einsum("ea,ab,eb->e", adjoint[self.elements], self.ke, vn)
        gradient = dfield + self.alpha*dr + indirect
        return phi/self.phi0 + self.alpha*(r/self.r0), gradient.reshape(NL, NZ)


    def discretize(self, density):
        return discretize(density, self.allowed, self.symmetric)

    def active_bands(self, binary):
        """Find components having edge contact with both terminals in each band."""
        count, regions = 0, []
        for allowed, source, ground in self.bands:
            labels, n = ndimage.label(allowed & binary)
            count += n
            def contacts(terminal):
                edges = np.isin(self.elements, terminal).sum(axis=1) >= 2
                return set(labels.ravel()[edges])
            connected = (contacts(source) & contacts(ground)) - {0}
            regions.append(np.isin(labels, list(connected)))
        metrics = dict(component_count=int(count),
                       source_ground_connected=all(m.any() for m in regions),
                       source_ground_copper_fraction=float(sum(m.sum() for m in regions)
                                                           / max(1, binary.sum())))
        return metrics, regions

    def solve_bands(self, density, active=None):
        """Solve unit potential on each region, then fit all drive voltages jointly."""
        fields, conductances, currents, tapes = [], [], [], []
        n = (NL+1)*(NZ+1)
        for k, (region, source, ground) in enumerate(self.bands):
            ix = np.flatnonzero(region if active is None else active[k])
            e = self.elements[ix]
            u = density.ravel()[ix]
            sigma = THICKNESS * (BACKGROUND + (COPPER - BACKGROUND)*u**PENALTY)
            entries = (sigma[:, None] * self.ke.ravel()).ravel()
            matrix = sparse.coo_matrix((entries, (e.repeat(4, 1).ravel(),
                                        np.tile(e, (1, 4)).ravel())), shape=(n, n)).tocsr()
            free = np.setdiff1d(np.unique(e), np.union1d(source, ground))
            v = np.zeros(n)
            v[source] = 1.
            lu = splu(matrix[free][:, free].tocsc())
            v[free] = lu.solve(-(matrix @ v)[free])
            ve = v[e]
            sheet = np.zeros(NL*NZ)
            sheet[ix] = sigma*(ve @ self.ds)
            dv = ve - ve[:, :1]
            energy = np.einsum("ij,jk,ik->i", dv, self.ke, dv)
            q = sigma @ energy
            if not q > 0:
                raise ArithmeticError("Nonpositive band conductance.")
            fields.append(self.field_matrix @ sheet)
            conductances.append(q)
            currents.append(sheet)
            tapes.append((ix, e, u, ve, sigma, energy, lu, free))
        fields = np.array(fields).T
        # Each column is one band's field at 1 V. Fit their weighted sum to the target.
        # 每列为一条导体带在 1 V 下产生的磁场，以各带电压为权重拟合目标场。
        amps = np.linalg.lstsq(fields, self.target, rcond=None)[0]
        return fields @ amps - self.target, np.array(conductances), amps, tapes, np.array(currents)

    def band_objective(self, density):
        """Adjoint with the mean of the separately normalized band resistances."""
        residual, q, amps, tapes, _ = self.solve_bands(density)
        weights = self.alpha*self.q0/len(q)
        loss = .5*(residual @ residual)/self.phi0 + np.sum(weights/q)
        gradient = np.zeros(NL*NZ)
        base = (residual @ self.field_matrix)/self.phi0
        for (ix, e, u, v, sigma, energy, lu, free), amp, cond, w in zip(tapes, amps, q, weights):
            t = amp*base[ix]
            rhs = np.bincount(e.ravel(), weights=((t*sigma)[:, None]*self.ds).ravel(),
                              minlength=(NL+1)*(NZ+1))
            adj = np.zeros_like(rhs)
            adj[free] = lu.solve(-rhs[free])
            z = t*(v @ self.ds) - w*energy/cond**2
            z += np.einsum("ij,jk,ik->i", adj[e], self.ke, v-v[:, :1])
            gradient[ix] = z*THICKNESS*(COPPER-BACKGROUND)*PENALTY*u**(PENALTY-1)
        return loss, gradient.reshape(NL, NZ)

    @cached_property
    def evaluation_matrix(self):
        return coupling(roi_points(13), self.signs)

    def evaluate_binary(self, binary):
        """Fit binary drive voltages and evaluate fields at fixed voltages."""
        if self.symmetric:
            metrics, active = self.active_bands(binary)
        else:
            metrics = connectivity(binary)
        metrics["copper_elements"] = int(binary.sum())
        points = roi_points(13)
        target = target_field(self.name, points)
        arrays = dict(points_m=points, target_T=target)
        peak = np.max(abs(target))
        metrics["sampled_peak_uT"] = float(1e6*peak)
        if not metrics["source_ground_connected"]:
            metrics["status"] = "disconnected"
            return metrics, arrays
        if self.symmetric:
            _, q, amps, _, sheet = self.solve_bands(binary.astype(float), active)
            current_sheet = amps @ sheet
        else:
            _, _, _, _, sheet, _, amp, _, r = self.solve(binary.astype(float))
            q, amps = np.array([1/r]), np.array([amp])
            current_sheet = sheet*amp
        prediction = self.evaluation_matrix @ current_sheet
        residual = prediction - target
        metrics.update(
            status="evaluated",
            max_field_residual_percent=float(100*np.max(abs(residual))/peak),
            rms_field_residual_percent=float(100*np.mean(residual**2)**.5/peak),
            pp_field_residual_percent=float(100*np.ptp(residual)/np.ptp(target)),
            relative_l2_percent=float(100*np.linalg.norm(residual)/np.linalg.norm(target)),
            dissipated_power_W=float(8*np.sum(amps**2*q)),
        )
        if len(amps) == 1:
            metrics.update(current_A=abs(float(amps[0]*q[0])), resistance_ohm=float(8/q[0]),
                           octant_voltage_V=float(amps[0]))
        else:
            metrics.update(band_current_A=(amps*q).tolist(), band_resistance_ohm=(8/q).tolist(),
                           band_octant_voltage_V=amps.tolist())
        arrays["prediction_T"] = prediction
        return metrics, arrays

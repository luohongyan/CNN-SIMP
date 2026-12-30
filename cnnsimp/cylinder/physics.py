"""Voltage-driven conduction on a cylindrical octant and its analytical adjoint."""

from dataclasses import dataclass
from itertools import product
from scipy.fft import rfft2, irfft2
import numpy as np
import scipy.ndimage
import scipy.sparse as sp
import scipy.sparse.linalg as spla

MU0 = 4e-7 * np.pi
SIGMA_CU = 5.99e7
SIGMA_AIR = 5e-15
WIRING = {"x": (1, -1, 1), "y": (-1, 1, 1), "z": (-1, -1, -1)}


@dataclass(frozen=True)
class Geometry:
    radius_m: float
    roi_radius_m: float
    thickness_m: float
    gradient_T_m: float


GEOMETRIES = {
    "compact": Geometry(0.010, 0.006, 0.001, 0.010),
    "large": Geometry(0.36, 0.18, 0.003, 0.040),
}


def sample_roi(radius, n, tolerance=0.0):
    grid = np.linspace(-radius, radius, n)
    points = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    return points[np.linalg.norm(points, axis=1) <= radius + tolerance]


class Mesh:
    def __init__(self, nl, nz, radius):
        self.radius = radius
        width = 2 * np.pi * radius / 4
        self.nl, self.nz = nl, nz
        self.ne = nl * nz
        self.nn = (nl + 1) * (nz + 1)
        # nodal coordinates (l,z)
        ls = np.linspace(0, width, nl + 1)
        zs = np.linspace(0, radius, nz + 1)
        LL, ZZ = np.meshgrid(ls, zs, indexing="ij")  # shape (nl+1, nz+1)
        self.node_l = LL.ravel()
        self.node_z = ZZ.ravel()
        self.dl = width / nl
        self.dz = radius / nz
        self.Ae = self.dl * self.dz
        # element -> node connectivity (4 nodes, CCW)
        nid = np.arange(self.nn).reshape(nl + 1, nz + 1)
        el = np.zeros((self.ne, 4), dtype=int)
        e = 0
        for i in range(nl):
            for j in range(nz):
                el[e] = [nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                e += 1
        self.elem = el
        # element centre (l,z)
        self.el_l = self.node_l[el].mean(axis=1)
        self.el_z = self.node_z[el].mean(axis=1)

    def node_index(self, i, j):
        return i * (self.nz + 1) + j


# ----------------------------------------------------------------------------
# Bilinear element matrices on a rectangle dl x dz
# ----------------------------------------------------------------------------
def element_matrices(dl, dz):
    """Return Ke (4x4 stiffness for unit conductivity) and Bl (2x4 -> dV/dl,
    dV/dz gradient operator evaluated at element centre)."""
    # 2x2 Gauss
    g = 1.0 / np.sqrt(3.0)
    gp = [(-g, -g), (g, -g), (g, g), (-g, g)]
    Ke = np.zeros((4, 4))
    for xi, eta in gp:
        dNdxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dNdeta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        # jacobian (rectangle): dl/2, dz/2
        dNdl = dNdxi * (2.0 / dl)
        dNdz = dNdeta * (2.0 / dz)
        B = np.vstack([dNdl, dNdz])
        detJ = (dl / 2) * (dz / 2)
        Ke += (B.T @ B) * detJ
    # gradient at centre (xi=eta=0)
    dNdxi = 0.25 * np.array([-1, 1, 1, -1])
    dNdeta = 0.25 * np.array([-1, -1, 1, 1])
    Bl = np.vstack([dNdxi * (2.0 / dl), dNdeta * (2.0 / dz)])  # rows: d/dl, d/dz
    return Ke, Bl


def build_coupling(mesh, roi, wiring, theta_offset=0.0):
    """C[m, ne] mapping base circumferential current Jl_e -> Bz at ROI pts."""
    wx, wy, wz = wiring
    theta0 = mesh.el_l / mesh.radius + float(theta_offset)  # (ne,)
    x1 = mesh.radius * np.cos(theta0)
    y1 = mesh.radius * np.sin(theta0)
    z1 = mesh.el_z
    # base circumferential unit direction
    ux = -np.sin(theta0)
    uy = np.cos(theta0)  # (ne,)
    Ae = mesh.Ae
    m = roi.shape[0]
    ne = mesh.ne
    C = np.zeros((m, ne))
    # Reflect one octant into the full cylinder using the winding polarity of each copy.
    # 按各镜像区域的绕组极性，将一个八分区的电流贡献扩展到整个圆柱。
    signs = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    for sx, sy, sz in signs:
        wsign = (wx if sx < 0 else 1) * (wy if sy < 0 else 1) * (wz if sz < 0 else 1)
        px = sx * x1
        py = sy * y1
        pz = sz * z1  # (ne,)
        jx = wsign * sx * ux
        jy = wsign * sy * uy  # copy unit current dir
        # R = r_field - r_source : shape (m, ne)
        Rx = roi[:, 0][:, None] - px[None, :]
        Ry = roi[:, 1][:, None] - py[None, :]
        Rz = roi[:, 2][:, None] - pz[None, :]
        Rn = (Rx**2 + Ry**2 + Rz**2) ** 1.5
        # (J x R)_z = jx*Ry - jy*Rx   (jz=0)
        C += (jx[None, :] * Ry - jy[None, :] * Rx) / Rn
    C *= (MU0 / (4 * np.pi)) * Ae
    return C


class Problem:
    """One axis, one geometry and one fixed pair of terminal node sets."""

    def __init__(
        self, axis, geometry, nl=128, nz=80, n_roi=13, alpha=100.0, volume_fraction=0.10
    ):
        self.axis = axis
        self.geometry = geometry
        self.mesh = Mesh(nl, nz, geometry.radius_m)
        self.p = 5.0
        self.alpha = alpha
        self.volume_fraction = volume_fraction
        self.thickness = geometry.thickness_m
        self.roi = sample_roi(geometry.roi_radius_m, n_roi, 1e-12)
        self.C = np.empty((len(self.roi), self.mesh.ne))
        # Limit peak memory during field assembly.
        for i in range(0, len(self.roi), 64):
            self.C[i : i + 64] = self.coupling(self.roi[i : i + 64])
        self.Bzobj = self.target(self.roi)
        self.Ke, self.Bl = element_matrices(self.mesh.dl, self.mesh.dz)
        self.bl_l = self.Bl[0]
        self._setup_terminals()
        self._precompute_assembly()
        self.init_norm = None
        self.evaluate(np.full(self.mesh.ne, volume_fraction), want_grad=False)

    def coupling(self, points):
        angle = -0.5 * np.pi if self.axis == "x" else 0.0
        return build_coupling(self.mesh, points, WIRING[self.axis], angle)

    def target(self, points):
        return self.geometry.gradient_T_m * points[:, "xyz".index(self.axis)]

    def _setup_terminals(self):
        m = self.mesh
        if self.axis == "z":
            self.D1 = np.array([m.node_index(0, j) for j in range(m.nz + 1)])
        else:
            seg = max(1, int(round(m.nl * 0.125)))
            self.D1 = np.array([m.node_index(i, m.nz) for i in range(seg + 1)])
        self.D2 = np.array([m.node_index(m.nl, j) for j in range(m.nz + 1)])
        self.fixed = np.unique(np.concatenate([self.D1, self.D2]))
        self.free = np.setdiff1d(np.arange(m.nn), self.fixed)
        self.Vbc = np.zeros(m.nn)
        self.Vbc[self.D1] = 1.0

    def connectivity(self, binary):
        """Return component count and fraction of copper spanning both terminals."""
        labels, n = scipy.ndimage.label(binary)
        connected = 0
        for k in range(1, n + 1):
            nodes = self.mesh.elem[(labels == k).ravel()]
            # Each contact must include a whole element edge, not just a corner.
            if all((np.isin(nodes, terminal).sum(axis=1) >= 2).any()
                   for terminal in (self.D1, self.D2)):
                connected += len(nodes)
        return int(n), connected / max(1, int(np.count_nonzero(binary)))

    def sheet_inductance(self, binary, info):
        """Regularized Neumann inductance of all eight octants in henries.

        Both tangential components are piecewise constant in each copper
        element. Autocorrelation evaluates the double sum on the subdivided
        sheet. Angle is periodic and axial displacement is zero-padded.
        """
        m = self.mesh
        keep = np.asarray(binary).ravel()
        if keep.size != m.ne or not np.isin(keep, [0, 1]).all():
            raise ValueError("Sheet inductance requires a binary layout.")
        keep = keep.astype(bool)
        current = abs(info["current"])
        if not keep.any() or not np.isfinite(current) or current == 0:
            raise ValueError("A finite nonzero reference current is required.")
        phi = info["V"][m.elem[keep]]
        sheet = (self.thickness * SIGMA_CU * info["Vin"]) * (phi @ self.Bl.T)
        # Expand the octant currents in the local (azimuthal, axial) bases.
        na, nz = 4 * m.nl, 2 * m.nz
        angle = m.el_l[keep] / m.radius - (np.pi / 2 if self.axis == "x" else 0)
        x, y = np.cos(angle), np.sin(angle)
        currents = np.zeros((2, na, nz))
        for sx, sy, sz in product((1, -1), repeat=3):
            signs = (sx, sy, sz)
            sign = np.prod([w for w, s in zip(WIRING[self.axis], signs) if s < 0])
            theta = np.arctan2(sy * y, sx * x)
            i = np.rint(theta * na / (2 * np.pi) - 0.5).astype(int) % na
            j = np.rint((sz * m.el_z[keep] + m.radius) / m.dz - 0.5).astype(int)
            currents[0, i, j] = sheet[:, 0] * (sign * sx * sy)
            currents[1, i, j] = sheet[:, 1] * (sign * sz)

        q = 3
        area = m.Ae / (q * q)
        na, nz = na * q, nz * q
        theta = 2 * np.pi * np.arange(na)[:, None] / na
        dz = np.arange(2 * nz)
        dz = np.minimum(dz, 2 * nz - dz) * (m.dz / q)
        chord = 2 * m.radius * np.sin(theta / 2)
        kernel = 1 / np.sqrt(chord**2 + dz**2 + area / np.pi)
        total = 0.0
        for component, values in enumerate(currents):
            moments = np.repeat(np.repeat(values * (area / current), q, 0), q, 1)
            spectrum = rfft2(moments, s=kernel.shape)
            corr = irfft2((spectrum * spectrum.conj()).real, s=kernel.shape)
            # Tangents rotate with angle. The axial basis is constant.
            if component == 0:
                corr *= np.cos(theta)
            total += np.sum(kernel * corr)
        return float(1e-7 * total)

    def metrics(self, rho, grid=17, *, electrical=False):
        """Fit once on the design grid and evaluate on a finer grid."""
        # Hold the fitted voltage fixed when sampling the denser ROI grid.
        # 在更密的 ROI 网格上评估磁场时，保持设计网格上拟合的电压不变。
        _, _, info = self.evaluate(rho.ravel(), want_grad=False)
        points = sample_roi(self.geometry.roi_radius_m, grid)
        current = info["Jl"] * info["Vin"]
        bz = np.concatenate(
            [
                self.coupling(points[i : i + 64]) @ current
                for i in range(0, len(points), 64)
            ]
        )
        target = self.target(points)
        peak = self.geometry.gradient_T_m * self.geometry.roi_radius_m
        errors = 100 * (bz - target) / peak
        result = dict(
            peak_error_percent=float(np.max(np.abs(errors))),
            rms_error_percent=float(np.sqrt(np.mean(errors**2))),
            resistance_octant_ohm=float(info["R"]),
            current_octant_A=float(abs(info["current"])),
            voltage_octant_V=float(abs(info["Vin"])),
            power_W=float(8 * info["current"] ** 2 * info["R"]),
            volume_fraction=float(np.mean(rho)),
            evaluation_points=len(points),
        )
        if electrical:
            inductance = self.sheet_inductance(rho, info)
            if not np.isfinite(inductance) or inductance <= 0:
                raise ArithmeticError("Nonpositive or nonfinite sheet inductance")
            efficiency = self.geometry.gradient_T_m / abs(info["current"])
            result.update(
                resistance_total_ohm=float(8 * info["R"]),
                inductance_uH=1e6 * inductance,
                magnetic_energy_J=float(0.5 * inductance * info["current"]**2),
                efficiency_mT_m_A=float(1e3 * efficiency),
                FoM_T2_m2_J=float(efficiency**2 / inductance),
            )
        return result, dict(points_m=points, field_T=bz, target_T=target)

    def _precompute_assembly(self):
        m = self.mesh
        nd = m.elem  # (ne,4)
        self.iK = np.kron(nd, np.ones((1, 4), int)).ravel()
        self.jK = np.kron(nd, np.ones((4, 1), int)).ravel()
        self.KeFlat = self.Ke.ravel()

    def sigma(self, rho):
        return SIGMA_AIR + (SIGMA_CU - SIGMA_AIR) * rho**self.p

    def dsigma(self, rho):
        return self.p * (SIGMA_CU - SIGMA_AIR) * rho ** (self.p - 1)

    # ---- assemble & solve FEM ------------------------------------------
    def solve_fem(self, sig):
        m = self.mesh
        sK = (self.KeFlat[None, :] * (self.thickness * sig)[:, None]).ravel()
        K = sp.csr_matrix((sK, (self.iK, self.jK)), shape=(m.nn, m.nn))
        Kff = K[self.free][:, self.free]
        Kfx = K[self.free][:, self.fixed]
        rhs = -Kfx @ self.Vbc[self.fixed]
        Vf = spla.spsolve(Kff.tocsc(), rhs)
        if not np.isfinite(Vf).all():
            raise ArithmeticError("Nonfinite potential in the sparse conduction solve")
        V = self.Vbc.copy()
        V[self.free] = Vf
        return K, V

    # ---- full evaluation: objective + adjoint gradient ------------------
    def evaluate(self, rho, want_grad=True, *, optimization_trial=False):
        m = self.mesh
        sig = self.sigma(rho)
        dsig = self.dsigma(rho)
        K, V = self.solve_fem(sig)

        Vnd = V[m.elem]  # (ne,4)
        g = Vnd @ self.bl_l  # dV/dl per element (ne,)
        Jl = self.thickness * sig * g  # circumferential current (ne,)
        Bz = self.C @ Jl  # (m,)

        # Least-squares voltage fit on the design grid.
        SBB = np.dot(Bz, self.Bzobj)
        SBz = np.dot(Bz, Bz)
        if not np.isfinite(SBz) or SBz <= 0:
            raise ArithmeticError("Cannot fit the voltage for an invalid or zero field")
        Vin = SBB / SBz
        phi = 0.5 * (np.dot(self.Bzobj, self.Bzobj) - SBB**2 / SBz)

        Q = V @ (K @ V)  # dissipated power
        # Near disconnection, cancellation can reverse the sign of a tiny Q.
        # Keep such trials in the Adam history only. Physical metrics require Q > 0.
        # 接近断路时，浮点相消可能使极小的 Q 变成负值。仅在 Adam 轨迹中
        # 保留这类试算点，计算物理指标时必须满足 Q > 0。
        if not np.isfinite(Q) or Q == 0 or (Q < 0 and not optimization_trial):
            raise ArithmeticError("Invalid unit-voltage Joule loss")
        R = 1.0 / Q

        if self.init_norm is None:
            self.init_norm = (phi, R)
        phi0, R0n = self.init_norm
        fB = phi / phi0
        fR = R / R0n
        f = fB + self.alpha * fR

        info = dict(
            f=f,
            fB=fB,
            fR=fR,
            phi=phi,
            R=R,
            Vin=Vin,
            Bz=Bz,
            V=V,
            Jl=Jl,
            Q=Q,
            current=Vin / R,
            Bscaled=Vin * Bz,
        )
        if not want_grad:
            return f, None, info

        # ---------- adjoint sensitivity ----------
        resid = Vin * Bz - self.Bzobj  # (m,)
        # dBz/dV : a_i vector (nn,). Bz_i = sum_e C_ie T sig_e (bl . Vnd_e)
        # dphi/dV = sum_i resid_i * Vin * dBz_i/dV
        w = resid * Vin  # (m,)
        # coefficient per element: cw_e = sum_i w_i C_ie * T sig_e
        cw = (w @ self.C) * (self.thickness * sig)  # (ne,)
        dphidV = np.zeros(m.nn)
        contrib = cw[:, None] * self.bl_l[None, :]  # (ne,4)
        np.add.at(dphidV, m.elem, contrib)
        dfBdV = dphidV / phi0

        KV = K @ V
        dfRdV = (-2.0 * KV / Q**2) / R0n  # d(fR)/dV

        dfdV = dfBdV + self.alpha * dfRdV

        # One adjoint solve accounts for the change in potential across all elements.
        # 一次伴随求解即可计入各单元密度变化引起的电势响应。
        lam = np.zeros(m.nn)
        Kff = K[self.free][:, self.free].tocsc()
        lam[self.free] = spla.spsolve(Kff, -dfdV[self.free])

        # explicit partials wrt rho
        # dBz_i/drho_e (explicit) = C_ie T dsig_e g_e
        dBz_drho_expl = self.C * (self.thickness * dsig * g)[None, :]  # (m, ne)
        dphi_drho = w @ dBz_drho_expl  # (ne,)
        dfB_drho = dphi_drho / phi0

        # dQ/drho_e (explicit) = T dsig_e (Vnd_e^T Ke Vnd_e)
        VKeV = np.einsum("ea,ab,eb->e", Vnd, self.Ke, Vnd)
        dQ_drho = self.thickness * dsig * VKeV
        dfR_drho = (-1.0 / Q**2) * dQ_drho / R0n

        df_drho_expl = dfB_drho + self.alpha * dfR_drho

        # adjoint term: lam^T (dK/drho_e) V = T dsig_e (lam_e^T Ke Vnd_e)
        Lnd = lam[m.elem]
        lamKeV = np.einsum("ea,ab,eb->e", Lnd, self.Ke, Vnd)
        df_adj = self.thickness * dsig * lamKeV

        df_drho = df_drho_expl + df_adj
        return f, df_drho, info

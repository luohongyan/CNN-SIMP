"""Quarter-cup surface FEM, bilateral Biot-Savart operator and adjoint."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

MU0 = 4e-7 * np.pi
SIGMA_CU = 5.99e7
SIGMA_AIR = 5.0e-15
T = 3e-3  # thickness (m)
RC = 60e-3  # cup radius (m)
D = 75e-3  # cup centre offset from x = 0 (m)
TH0 = 0.15  # polar cutout (rad)
R_ROI = 25e-3
ZROI = -33e-3
GX = 0.040  # T/m
VF = 0.25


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


class BreastProblem:
    """Optimize one quarter cup, summing all eight copies in the field model."""

    def __init__(self, nphi=64, nth=48, n_roi=11, *, conductance="global"):
        if conductance not in ("global", "joule"):
            raise ValueError("Expected conductance='global' or 'joule'")
        self.conductance = conductance
        self.np_, self.nt = nphi, nth
        self.p = 5.0
        self.alpha = 1.0
        self.phi_max = np.pi / 2
        self.ne = nphi * nth
        nphi_nodes = nphi + 1
        self.nn = nphi_nodes * (nth + 1)
        ph = np.linspace(0, self.phi_max, nphi_nodes)
        th = np.linspace(TH0, np.pi / 2, nth + 1)
        self.dph = ph[1] - ph[0]
        self.dth = th[1] - th[0]
        PH, THg = np.meshgrid(ph, th, indexing="ij")
        self.node_ph = PH.ravel()
        self.node_th = THg.ravel()
        nid = np.arange(self.nn).reshape(nphi_nodes, nth + 1)
        el = np.zeros((self.ne, 4), int)
        e = 0
        for i in range(nphi):
            ii = i + 1
            for j in range(nth):
                el[e] = [nid[i, j], nid[ii, j], nid[ii, j + 1], nid[i, j + 1]]
                e += 1
        self.elem = el
        self.el_ph = self.node_ph[el].mean(1)
        self.el_th = self.node_th[el].mean(1)
        self.el_row = np.arange(self.ne) % nth
        thc = (th[:-1] + th[1:]) / 2
        self.row_a = RC * np.sin(thc) * self.dph
        self.row_b = np.full(nth, RC * self.dth)
        self.row_Ke = []
        self.row_Bl = []
        for j in range(nth):
            Ke, Bl = element_matrices(self.row_a[j], self.row_b[j])
            self.row_Ke.append(Ke)
            self.row_Bl.append(Bl)
        self.A_e = self.row_a[self.el_row] * self.row_b[self.el_row]
        st = np.sin(self.el_th)
        ct = np.cos(self.el_th)
        cp = np.cos(self.el_ph)
        spn = np.sin(self.el_ph)
        self.dxc = RC * st * cp  # x-offset from cup centre
        self.py = RC * st * spn
        self.pz = -RC * ct
        self.uphx = -spn
        self.uphy = cp
        self.uthx = ct * cp
        self.uthy = ct * spn
        g = np.linspace(-R_ROI, R_ROI, n_roi)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        P = P[np.linalg.norm(P, axis=1) <= R_ROI + 1e-12]
        self.roi = P + np.array([D, 0, ZROI])
        self.Bzobj = GX * (self.roi[:, 0] - D)

        self._coupling()
        self._bc(nid)
        self._assembly()
        self.init_norm = None

    def _copies(self):
        # Reflect across the local x and y planes, then between cups.
        # Reversing the drive for the y reflection sets the desired parity.
        for sf in (1, -1):
            for sy in (1, -1):
                for sc in (1, -1):
                    yield sf, sy, sc, sy

    def _geom_copy(self, sf, sy, sc):
        px = sc * (D + sf * self.dxc)
        py = sy * self.py
        pz = self.pz
        return px, py, pz

    def _coupling(self):
        m = self.roi.shape[0]
        self.Cph = np.zeros((m, self.ne))
        self.Cth = np.zeros((m, self.ne))
        # Symmetry lets us sample one ROI while summing the fields of both cups.
        # 利用对称性只在一侧杯内采样，磁场包含两个杯面的贡献。
        for sf, sy, sc, ws in self._copies():
            px, py, pz = self._geom_copy(sf, sy, sc)
            Rx = self.roi[:, 0][:, None] - px
            Ry = self.roi[:, 1][:, None] - py
            Rz = self.roi[:, 2][:, None] - pz
            Rn = (Rx**2 + Ry**2 + Rz**2) ** 1.5
            for ux, uy, C in [
                (self.uphx, self.uphy, self.Cph),
                (self.uthx, self.uthy, self.Cth),
            ]:
                jx = ws * sc * sf * ux
                jy = ws * sy * uy
                C += (self.A_e[None, :] * (jx[None, :] * Ry - jy[None, :] * Rx)) / Rn
        self.Cph *= MU0 / (4 * np.pi)
        self.Cth *= MU0 / (4 * np.pi)

    def _bc(self, nid):
        """Impose 1 V on the short rim segment and ground the far meridian."""
        seg = max(1, int(round(self.np_ * 0.15)))
        self.D1 = nid[: seg + 1, -1]
        self.D2 = nid[-1, :]
        self.fixed = np.unique(np.concatenate([self.D1, self.D2]))
        self.free = np.setdiff1d(np.arange(self.nn), self.fixed)
        self.Vbc = np.zeros(self.nn)
        self.Vbc[self.D1] = 1.0

    def _assembly(self):
        nd = self.elem
        self.iK = np.kron(nd, np.ones((1, 4), int)).ravel()
        self.jK = np.kron(nd, np.ones((4, 1), int)).ravel()
        self.KeF = np.stack([self.row_Ke[j].ravel() for j in self.el_row])

    def sigma(self, rho):
        return SIGMA_AIR + (SIGMA_CU - SIGMA_AIR) * rho**self.p

    def dsigma(self, rho):
        return self.p * (SIGMA_CU - SIGMA_AIR) * rho ** (self.p - 1)

    def solve_fem(self, sig):
        sK = (self.KeF * (T * sig)[:, None]).ravel()
        K = sp.csr_matrix((sK, (self.iK, self.jK)), shape=(self.nn, self.nn))
        rhs = -(K[self.free][:, self.fixed] @ self.Vbc[self.fixed])
        V = self.Vbc.copy()
        V[self.free] = spla.spsolve(K[self.free][:, self.free].tocsc(), rhs)
        return K, V

    def grads(self, V):
        Vnd = V[self.elem]
        gph = np.empty(self.ne)
        gth = np.empty(self.ne)
        for j in range(self.nt):
            sel = self.el_row == j
            B = self.row_Bl[j]
            gph[sel] = Vnd[sel] @ B[0]
            gth[sel] = Vnd[sel] @ B[1]
        return gph, gth

    def evaluate(self, rho, want_grad=True):
        """Use one fitted amplitude per design. Normalize on the first evaluation."""
        sig = self.sigma(rho)
        dsig = self.dsigma(rho)
        K, V = self.solve_fem(sig)
        gph, gth = self.grads(V)
        Jph = T * sig * gph
        Jth = T * sig * gth
        Bz = self.Cph @ Jph + self.Cth @ Jth
        SBB = Bz @ self.Bzobj
        SBz = Bz @ Bz
        Vin = SBB / SBz if SBz > 0 else 0.0
        phi = 0.5 * (self.Bzobj @ self.Bzobj - (SBB**2 / SBz if SBz > 0 else 0.0))
        Ke3 = self.KeF.reshape(self.ne, 4, 4)
        if self.conductance == "joule":
            # Subtract an elementwise reference to avoid cancellation at small currents.
            # 减去各单元的参考电位，减小微弱电流下的数值相消误差。
            nodes = V[self.elem]
            u = nodes - nodes[:, :1]
            local = np.einsum("ea,eab,eb->e", u, Ke3, u)
            if not np.all(local >= 0) or not np.all(sig > 0):
                raise FloatingPointError("Invalid local Joule loss")
            Q = np.sum(T * sig * local)
        else:
            Q = V @ (K @ V)
        if not np.isfinite(Q) or Q == 0:
            raise FloatingPointError("Degenerate unit-voltage FEM solve")
        Rr = 1.0 / Q
        if self.init_norm is None:
            self.init_norm = (phi, Rr)
        p0, R0n = self.init_norm
        f = phi / p0 + self.alpha * (Rr / R0n)
        info = dict(
            f=f,
            fB=phi / p0,
            fR=Rr / R0n,
            phi=phi,
            R=Rr,
            Vin=Vin,
            V=V,
            Jph=Jph,
            Jth=Jth,
            Bz=Bz,
            Q=Q,
            current=Vin / Rr,
        )
        if not want_grad:
            return f, None, info
        w = (Vin * Bz - self.Bzobj) * Vin
        cph = (w @ self.Cph) * (T * sig)
        cth = (w @ self.Cth) * (T * sig)
        dphidV = np.zeros(self.nn)
        for j in range(self.nt):
            sel = self.el_row == j
            B = self.row_Bl[j]
            contrib = cph[sel, None] * B[0][None, :] + cth[sel, None] * B[1][None, :]
            np.add.at(dphidV, self.elem[sel], contrib)
        if self.conductance == "joule":
            du = (T * sig)[:, None] * np.einsum(
                "eab,eb->ea", Ke3 + Ke3.transpose(0, 2, 1), u
            )
            # Each local voltage difference depends on the first node.
            du[:, 0] -= du.sum(axis=1)
            gradQ = np.zeros(self.nn)
            np.add.at(gradQ, self.elem, du)
            dfdV = dphidV / p0 + self.alpha * (-gradQ / Q**2) / R0n
        else:
            dfdV = dphidV / p0 + self.alpha * (-2.0 * (K @ V) / Q**2) / R0n
        lam = np.zeros(self.nn)
        lam[self.free] = spla.spsolve(K[self.free][:, self.free].tocsc(), -dfdV[self.free])
        dphi = (w @ (self.Cph * (T * dsig * gph)[None, :])) + (
            w @ (self.Cth * (T * dsig * gth)[None, :])
        )
        Vnd = V[self.elem]
        Lnd = lam[self.elem]
        if self.conductance == "joule":
            dQ = T * dsig * local
        else:
            dQ = T * dsig * np.einsum("ea,eab,eb->e", Vnd, Ke3, Vnd)
        lamKeV = T * dsig * np.einsum("ea,eab,eb->e", Lnd, Ke3, Vnd)
        return f, dphi / p0 + self.alpha * (-dQ / Q**2) / R0n + lamKeV, info

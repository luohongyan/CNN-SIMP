"""NumPy five-stage decoder and reverse pass based on Hoyer et al. (2019)."""
import numpy as np


def im2col_k(x, k):
    """Same-padded image-to-columns for an odd square kernel."""
    C, H, W = x.shape
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    cols = np.empty((C * k * k, H * W))
    idx = 0
    for c in range(C):
        for di in range(k):
            for dj in range(k):
                cols[idx] = xp[c, di : di + H, dj : dj + W].ravel()
                idx += 1
    return cols


def conv_fwd_k(x, Wt, b, k):
    C, H, W = x.shape
    cols = im2col_k(x, k)
    y = Wt @ cols + b[:, None]
    return y.reshape(-1, H, W), cols


def conv_bwd_k(gy, cols, Wt, xshape, k):
    """Backpropagation companion for :func:`conv_fwd_k`."""
    Cout, H, W = gy.shape
    G = gy.reshape(Cout, -1)
    gW = G @ cols.T
    gb = G.sum(axis=1)
    gcols = Wt.T @ G
    Cin = xshape[0]
    p = k // 2
    gx = np.zeros((Cin, H + 2 * p, W + 2 * p))
    idx = 0
    for c in range(Cin):
        for di in range(k):
            for dj in range(k):
                gx[c, di : di + H, dj : dj + W] += gcols[idx].reshape(H, W)
                idx += 1
    return gx[:, p:-p, p:-p], gW, gb


# ---------- bilinear x2 upsample (fixed linear op) ----------
def up_fwd(x):
    C, H, W = x.shape
    y = np.zeros((C, 2 * H, 2 * W))
    # Use the original left-biased sampling grid and replicate edge values.
    # 沿用原有偏左的采样网格，以边界值填充外围。
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    w = [(0.75, 0.25), (0.25, 0.75)]
    for oi in range(2):
        for oj in range(2):
            a, b = w[oi]
            c, d = w[oj]
            y[:, oi::2, oj::2] = (
                a * c * xp[:, 0:H, 0:W]
                + a * d * xp[:, 0:H, 1 : W + 1]
                + b * c * xp[:, 1 : H + 1, 0:W]
                + b * d * xp[:, 1 : H + 1, 1 : W + 1]
            )
    return y


def up_bwd(gy):
    C, H2, W2 = gy.shape
    H, W = H2 // 2, W2 // 2
    gxp = np.zeros((C, H + 2, W + 2))
    w = [(0.75, 0.25), (0.25, 0.75)]
    for oi in range(2):
        for oj in range(2):
            a, b = w[oi]
            c, d = w[oj]
            g = gy[:, oi::2, oj::2]
            gxp[:, 0:H, 0:W] += a * c * g
            gxp[:, 0:H, 1 : W + 1] += a * d * g
            gxp[:, 1 : H + 1, 0:W] += b * c * g
            gxp[:, 1 : H + 1, 1 : W + 1] += b * d * g
    gx = gxp[:, 1:-1, 1:-1].copy()
    # Each padded copy contributes to the gradient of the original edge or corner.
    # 将填充位置的梯度累加到对应的边界点或角点。
    gx[:, 0, :] += gxp[:, 0, 1:-1]
    gx[:, -1, :] += gxp[:, -1, 1:-1]
    gx[:, :, 0] += gxp[:, 1:-1, 0]
    gx[:, :, -1] += gxp[:, 1:-1, -1]
    gx[:, 0, 0] += gxp[:, 0, 0]
    gx[:, 0, -1] += gxp[:, 0, -1]
    gx[:, -1, 0] += gxp[:, -1, 0]
    gx[:, -1, -1] += gxp[:, -1, -1]
    return gx


# ---------- decoder ----------
class HoyerDecoder:
    """Trainable code, dense mapping and five convolutions with spatial offsets."""

    def __init__(self, nl, nz, seed=0):
        latent_size = 128
        dense_channels = 16
        filters = (64, 32, 16, 8, 1)
        if nl % 8 or nz % 8:
            raise ValueError("HoyerDecoder requires output dimensions divisible by 8")
        rng = np.random.default_rng(seed)
        self.nl, self.nz = nl, nz
        self.filters = filters
        # Three doublings take the coarse feature maps to the quarter-cup mesh.
        # 粗尺度特征图经三次二倍上采样后达到四分之一杯面的网格分辨率。
        self.resizes = (1, 2, 2, 2, 1)
        h0, w0 = nl // 8, nz // 8
        self.params = {
            "z": rng.normal(0.0, 1.0, latent_size),
            "Wd": rng.normal(
                0.0, np.sqrt(2.0 / latent_size), (latent_size, h0 * w0 * dense_channels)
            ),
            "bd": np.zeros(h0 * w0 * dense_channels),
        }
        cin = dense_channels
        h, w = h0, w0
        for i, (resize, cout) in enumerate(zip(self.resizes, filters)):
            h *= resize
            w *= resize
            self.params[f"W{i}"] = rng.normal(
                0.0, np.sqrt(2.0 / (cin * 25)), (cout, cin * 25)
            )
            self.params[f"b{i}"] = np.zeros(cout)
            self.params[f"o{i}"] = np.zeros((cout, h, w))
            cin = cout

    @staticmethod
    def _norm(x, eps=1e-6):
        mean = x.mean()
        std = np.sqrt(np.mean((x - mean) ** 2) + eps)
        return (x - mean) / std, (x, mean, std)

    @staticmethod
    def _norm_bwd(g, cache):
        x, mean, std = cache
        y = (x - mean) / std
        return (g - g.mean() - y * np.mean(g * y)) / std

    def forward(self):
        h0 = self.params["z"] @ self.params["Wd"] + self.params["bd"]
        dense_channels = self.params["Wd"].shape[1] // ((self.nl // 8) * (self.nz // 8))
        h = h0.reshape(dense_channels, self.nl // 8, self.nz // 8)
        cache = []
        for i, resize in enumerate(self.resizes):
            t = np.tanh(h)
            u = up_fwd(t) if resize == 2 else t
            n, ncache = self._norm(u)
            y, cols = conv_fwd_k(n, self.params[f"W{i}"], self.params[f"b{i}"], 5)
            # The convolution bias is shared across a channel. Each location also has its own offset.
            # 同一通道共享卷积偏置，每个空间位置另有独立的可学习偏移量。
            h = y + self.params[f"o{i}"]
            cache.append((t, ncache, cols, resize))
        self._cache = cache
        return h[0]

    def backward(self, glogits):
        grads = {}
        gh = glogits[None, :, :]
        cache = self._cache
        for i in reversed(range(len(self.filters))):
            t, ncache, cols, resize = cache[i]
            grads[f"o{i}"] = gh
            gn, gW, gb = conv_bwd_k(gh, cols, self.params[f"W{i}"], ncache[0].shape, 5)
            grads[f"W{i}"], grads[f"b{i}"] = gW, gb
            gu = self._norm_bwd(gn, ncache)
            gt = up_bwd(gu) if resize == 2 else gu
            gh = gt * (1.0 - t**2)
        # The dense layer passes gradients to the latent vector, which Adam also updates.
        # 梯度经全连接层传回潜向量，Adam 同时更新潜向量和网络权重。
        flat = gh.ravel()
        grads["Wd"] = np.outer(self.params["z"], flat)
        grads["bd"] = flat
        grads["z"] = self.params["Wd"] @ flat
        return grads


class Adam:
    def __init__(self, params, lr=2e-2):
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mh = self.m[k] / (1 - b1**self.t)
            vh = self.v[k] / (1 - b2**self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + eps)

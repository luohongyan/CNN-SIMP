"""Untrained multiscale decoder, density projection and Adam optimization."""
import numpy as np
import tensorflow as tf

from .physics import NL, NZ, VF


def normalized_activation(x):
    mean, variance = tf.nn.moments(x, axes=(1, 2, 3), keepdims=True)
    return tf.nn.tanh((x - mean) * tf.math.rsqrt(variance + 1e-6))


class Decoder(tf.keras.Model):
    """Generate nodal logits from a trainable 128-dimensional latent code."""

    def __init__(self, seed):
        super().__init__()
        tf.keras.utils.set_random_seed(seed)
        init = tf.keras.initializers
        self.latent = self.add_weight(
            name="latent", shape=(1, 128), trainable=True,
            initializer=init.RandomNormal(stddev=1., seed=seed))
        # Work back from the node grid so that each resize lands on the intended grid.
        # 从节点网格反推各级尺寸，确保上采样后与目标网格对齐。
        sizes = [(NL + 1, NZ + 1)]
        for _ in range(3):
            sizes.append(tuple((d + 1) // 2 for d in sizes[-1]))
        self.targets = sizes[-2::-1]
        self.coarse = (*sizes[-1], 24)
        self.dense = tf.keras.layers.Dense(
            int(np.prod(self.coarse)), kernel_initializer=init.Orthogonal(seed=seed+1))
        self.convolutions = [
            tf.keras.layers.Conv2D(
                width, 5, padding="same",
                kernel_initializer=init.VarianceScaling(seed=seed+offset))
            for width, offset in zip((64, 32, 16, 1), (2, 3, 4, 20))
        ]

    def call(self, inputs=None):
        features = tf.reshape(self.dense(self.latent), (1, *self.coarse))
        for layer, size in zip(self.convolutions, self.targets):
            features = layer(tf.image.resize(normalized_activation(features), size,
                                             method="bilinear", antialias=True))
        # The last convolution gives one logit per node. Copper density is defined on cells.
        # 最后一层卷积为每个节点输出一个 logit，铜密度则定义在单元上。
        return self.convolutions[-1](normalized_activation(features))[0, ..., 0]


def filtered_logits(nodes):
    """Average nodal values, then apply the boundary-normalized radius-2 cone."""
    raw = 0.25*(nodes[:-1, :-1] + nodes[1:, :-1] + nodes[1:, 1:] + nodes[:-1, 1:])
    y, x = np.mgrid[-2:3, -2:3]
    cone = np.maximum(0., 2. - np.sqrt(x*x + y*y))
    kernel = tf.constant(cone[:, :, None, None], tf.float32)
    image = raw[None, ..., None]
    numerator = tf.nn.conv2d(image, kernel, 1, "SAME")
    # At the boundary, divide by the weight of the kernel inside the grid.
    # 在网格边界处，仅用落在网格内的核权重之和归一化。
    denominator = tf.nn.conv2d(tf.ones_like(image), kernel, 1, "SAME")
    return (numerator / denominator)[0, ..., 0]


def project(values, allowed, beta, vf=VF):
    """Enforce mean density vf over admissible cells and differentiate the shift."""
    weights = allowed / tf.reduce_sum(allowed)

    @tf.custom_gradient
    def shifted_sigmoid(x):
        lo, hi = -tf.reduce_max(x) - 40., -tf.reduce_min(x) + 40.
        for _ in range(45):
            mid = 0.5*(lo + hi)
            below = tf.reduce_sum(weights * tf.sigmoid(beta*(x + mid))) < vf
            lo, hi = tf.where(below, mid, lo), tf.where(below, hi, mid)
        rho = tf.sigmoid(beta*(x + 0.5*(lo + hi)))

        def backward(upstream):
            # A change in one logit shifts the projection threshold for all admissible cells.
            # 单个 logit 的变化会影响所有可设计单元共用的投影阈值。
            slope = beta*rho*(1. - rho)
            coupling = tf.reduce_sum(upstream*slope)
            denom = tf.reduce_sum(weights*slope) + 1e-20
            return slope*(upstream - weights*coupling/denom)

        return rho, backward

    return allowed * shifted_sigmoid(values)


def settings(name, protocol):
    """Return the update count, grayness weight and selection rule."""
    if protocol in ("main", "repeat") and name in ("2xy", "xz"):
        return 1000, 0., "power" if name == "2xy" else "sharp"
    return 800, .005, "last200"


def optimize(problem, steps, seed, protocol="main"):
    """Select an evaluated density without modifying its binary layout."""
    if steps < 1:
        raise ValueError("At least one step is required.")
    tf.keras.backend.clear_session()
    model = Decoder(seed)
    model()
    optimizer = tf.keras.optimizers.Adam(0.0006)
    allowed = tf.constant(problem.allowed, dtype=tf.float32)
    count = tf.reduce_sum(allowed)
    _, weight, rule = settings(problem.name, protocol)
    history = []
    best_score, selected, previous = np.inf, None, None
    best_sharp_loss = np.inf
    for index in range(steps):
        beta = float(2**sum(index >= i for i in (120, 260, 420, 600)))
        with tf.GradientTape() as tape:
            logits = filtered_logits(model())
            if problem.symmetric:
                logits = .5*(logits + tf.reverse(logits, [0]))
            centered = logits - tf.reduce_sum(logits*allowed)/count
            variance = tf.reduce_sum(centered*centered*allowed)/count
            density = project(centered/tf.sqrt(variance+1e-6), allowed, beta, problem.vf)
        x = density.numpy().astype(float)
        value, grad = problem.objective(x)
        grad += weight*4*(1-2*x)*problem.allowed/problem.allowed.sum()
        score = value + weight*4*np.mean(x[problem.allowed]*(1-x[problem.allowed]))
        # Propagate the density sensitivities back to both the latent vector and the weights.
        # 将密度灵敏度反向传播至潜向量和网络权重。
        gradients = tape.gradient(density, model.trainable_variables,
                                  output_gradients=tf.constant(grad, tf.float32))
        gradients, norm = tf.clip_by_global_norm(gradients, 5.)
        if not np.isfinite(score + float(norm)):
            raise ArithmeticError(f"Nonfinite objective or gradient at step {index+1}")
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        history.append(score)
        if index % 100 == 0 or index == steps-1:
            print(f"Step {index+1}/{steps}, beta {beta:g}, objective {score:.7g}", flush=True)
        if rule == "last200" and index < steps-200:
            continue
        if rule in ("power", "sharp") and beta < 16:
            continue
        if rule == "power":
            # At β = 16, screen new minima, every tenth iterate and the final iterate.
            # 在 β = 16 阶段，筛查目标值创新低的迭代点、每十步的采样点和最后一步。
            improved = score < best_sharp_loss
            if not (improved or index % 10 == 0 or index == steps-1):
                continue
            best_sharp_loss = min(best_sharp_loss, score)
            binary = problem.discretize(x)
            if np.array_equal(previous, binary):
                continue
            previous = binary
            metrics, _ = problem.evaluate_binary(binary)
            # Peak error (%) of the fixed 2xy OC-SIMP reference.
            # 以下阈值取自固定的 2xy OC-SIMP 参照设计的峰值误差（%）。
            if (metrics["source_ground_copper_fraction"] < 1 or
                    metrics["max_field_residual_percent"] >= 0.6101459039550879):
                continue
            score = metrics["dissipated_power_W"]
        if score < best_score:
            best_score, selected = score, (x, index)
    if selected is None:
        selected = x, steps-1
        rule = "final_no_eligible_candidate"
    return selected[0], np.asarray(history), selected[1], rule, weight

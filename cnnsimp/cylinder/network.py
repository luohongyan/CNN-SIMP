"""Per-instance CNN-SIMP optimization with an analytical FEM gradient."""

import warnings

import numpy as np
import tensorflow as tf


class Decoder(tf.keras.Model):
    """Compact cylinder: five convolutions producing one logit per element."""

    def __init__(self, nl, nz, seed, base_channels, latent_size=128):
        super().__init__()
        widths = (
            base_channels * 4,
            base_channels * 2,
            base_channels,
            base_channels // 2,
            1,
        )
        tf.keras.utils.set_random_seed(seed)
        self.base_shape = (nl // 8, nz // 8, base_channels)
        # Adam updates the latent vector together with the decoder weights.
        # 潜向量与解码器权重一起由 Adam 更新。
        self.z = self.add_weight(
            name="latent",
            shape=(1, latent_size),
            trainable=True,
            initializer=tf.keras.initializers.RandomNormal(stddev=1.0, seed=seed),
        )
        self.dense = tf.keras.layers.Dense(
            int(np.prod(self.base_shape)),
            kernel_initializer=tf.keras.initializers.Orthogonal(seed=seed + 1),
        )
        self.targets = [
            (nl // 8, nz // 8),
            (nl // 4, nz // 4),
            (nl // 2, nz // 2),
            (nl, nz),
            (nl, nz),
        ]
        self.layers_ = [
            tf.keras.layers.Conv2D(
                width,
                5,
                padding="same",
                activation=None,
                kernel_initializer=tf.keras.initializers.VarianceScaling(
                    seed=seed + 2 + i
                ),
            )
            for i, width in enumerate(widths)
        ]
        # Each channel has a trainable spatial offset at its own resolution.
        # 每个通道都有与当前分辨率匹配的可学习空间偏置。
        self.offsets = [
            self.add_weight(
                name=f"offset_{i}",
                shape=(1, h, w, ch),
                initializer="zeros",
                trainable=True,
            )
            for i, ((h, w), ch) in enumerate(zip(self.targets, widths))
        ]

    def call(self, _=None):
        value = tf.reshape(self.dense(self.z), (1,) + self.base_shape)
        for layer, offset, target in zip(self.layers_, self.offsets, self.targets):
            mean = tf.reduce_mean(value, axis=(1, 2, 3), keepdims=True)
            std = tf.math.reduce_std(value, axis=(1, 2, 3), keepdims=True)
            value = tf.nn.tanh((value - mean) / (std + 1e-6))
            if value.shape[1:3] != target:
                value = tf.image.resize(
                    value, target, method="bilinear", antialias=True
                )
            value = layer(value) + offset
        return value[0, ..., 0]


def global_normalization(value):
    mean, variance = tf.nn.moments(value, axes=(1, 2, 3), keepdims=True)
    return (value - mean) * tf.math.rsqrt(variance + 1e-6)


class NodalDecoder(tf.keras.Model):
    """Large cylinder: four convolutions producing one logit per mesh node."""

    def __init__(self, nl, nz, seed=13, latent_size=128,
                 coarse_channels=24, channels=(64, 32, 16)):
        super().__init__()
        tf.keras.utils.set_random_seed(seed)
        # Work backward from the node grid so each resize lands on the exact target.
        # 从节点网格反推各层尺寸，使上采样后的特征图与目标网格精确对齐。
        shapes = [(nl + 1, nz + 1)]
        for _ in channels:
            h, w = shapes[-1]
            shapes.append(((h + 1) // 2, (w + 1) // 2))
        self.targets = list(reversed(shapes[:-1]))
        low_h, low_w = shapes[-1]
        self.low_shape = (low_h, low_w, coarse_channels)
        self.z = self.add_weight(
            name="latent", shape=(1, latent_size), trainable=True,
            initializer=tf.keras.initializers.RandomNormal(
                stddev=1.0, seed=seed))
        self.dense = tf.keras.layers.Dense(
            low_h * low_w * coarse_channels,
            kernel_initializer=tf.keras.initializers.Orthogonal(seed=seed + 1))
        self.blocks = [
            tf.keras.layers.Conv2D(
                width, 5, padding="same", activation=None,
                kernel_initializer=tf.keras.initializers.VarianceScaling(
                    seed=seed + 2 + index))
            for index, width in enumerate(channels)
        ]
        self.output_layer = tf.keras.layers.Conv2D(
            1, 5, padding="same", activation=None,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                seed=seed + 20))

    def call(self, _=None):
        value = self.dense(self.z)
        value = tf.reshape(value, (1,) + self.low_shape)
        for block, target in zip(self.blocks, self.targets):
            value = tf.nn.tanh(global_normalization(value))
            value = tf.image.resize(value, target, method="bilinear",
                                    antialias=True)
            value = block(value)
        # The last convolution yields logits. The volume constraint acts below.
        # 最后一层卷积输出未约束的 logits，随后通过体积约束投影得到密度。
        return self.output_layer(
            tf.nn.tanh(global_normalization(value)))[0, ..., 0]


def element_density(nodes):
    """C0 nodal interpolation evaluated as the four-node element mean."""
    return 0.25 * (nodes[:-1, :-1] + nodes[1:, :-1] +
                   nodes[1:, 1:] + nodes[:-1, 1:])


def fixed_volume_nodes(logits, target, beta=1.0):
    """Exact-volume sigmoid projection with its implicit constrained gradient.

    If x=sigmoid(logits+b), b is chosen so the element-mean volume is target.
    The custom VJP includes db/dlogits, so every first-order update lies in the
    constant-volume tangent space.  Treating b as a stopped constant gives an
    incorrect CNN gradient even though the forward volume is exact.
    """
    # Each element assigns a quarter of its volume to each corner node.
    # 单元体积由四个角点均分，因此边界节点与内部节点的权重不同。
    ones = tf.ones_like(logits[:-1, :-1])
    weights = (tf.pad(ones, [[0, 1], [0, 1]]) +
               tf.pad(ones, [[1, 0], [0, 1]]) +
               tf.pad(ones, [[1, 0], [1, 0]]) +
               tf.pad(ones, [[0, 1], [1, 0]]))
    weights /= 4.0 * tf.cast(tf.size(ones), tf.float32)

    @tf.custom_gradient
    def project(values):
        lower = -tf.reduce_max(values) - 40.0
        upper = -tf.reduce_min(values) + 40.0
        for _ in range(36):
            middle = 0.5 * (lower + upper)
            nodes = tf.sigmoid(beta * (values + middle))
            too_little = tf.reduce_sum(weights * nodes) < target
            lower = tf.where(too_little, middle, lower)
            upper = tf.where(too_little, upper, middle)
        nodes = tf.sigmoid(beta * (values + 0.5 * (lower + upper)))

        def gradient(upstream):
            slope = beta * nodes * (1.0 - nodes)
            # The shared shift changes with every logit to keep the volume fixed.
            # 任一节点的 logit 变化都会改变公共偏移量，求导时须计入这一项。
            coupled = tf.reduce_sum(upstream * slope)
            denominator = tf.reduce_sum(weights * slope) + 1e-20
            return slope * (upstream - weights * coupled / denominator)

        return nodes, gradient

    return project(logits)


def cone_kernel(radius):
    extent = int(np.ceil(radius))
    yy, xx = np.mgrid[-extent : extent + 1, -extent : extent + 1]
    kernel = np.maximum(0.0, radius - np.sqrt(xx * xx + yy * yy))
    return tf.constant(kernel[:, :, None, None], tf.float32)


def cone_filter(density, radius):
    """Normalized differentiable cone filter, including boundary correction."""
    if radius <= 0:
        return density
    kernel = cone_kernel(radius)
    image = density[None, ..., None]
    numerator = tf.nn.conv2d(image, kernel, strides=1, padding="SAME")
    # Renormalize the truncated filter at the edges of the octant.
    # 八分区边缘处的滤波核被截断，需按实际覆盖范围重新归一化。
    denominator = tf.nn.conv2d(tf.ones_like(image), kernel, strides=1, padding="SAME")
    return (numerator / denominator)[0, ..., 0]


def fixed_volume_elements(logits, target, beta=1.0):
    """Exact-volume sigmoid projection for a directly generated element field."""

    @tf.custom_gradient
    def project(values):
        lower = -tf.reduce_max(values) - 40.0
        upper = -tf.reduce_min(values) + 40.0
        for _ in range(36):
            middle = 0.5 * (lower + upper)
            density = tf.sigmoid(beta * (values + middle))
            lower = tf.where(tf.reduce_mean(density) < target, middle, lower)
            upper = tf.where(tf.reduce_mean(density) < target, upper, middle)
        density = tf.sigmoid(beta * (values + 0.5 * (lower + upper)))

        def gradient(upstream):
            slope = beta * density * (1.0 - density)
            correction = tf.reduce_mean(upstream * slope) / (
                tf.reduce_mean(slope) + 1e-20
            )
            return slope * (upstream - correction)

        return density, gradient

    return project(logits)


def fem_objective(problem, nl, nz):
    """Wrap the exact NumPy FEM/adjoint pair as a TensorFlow custom VJP."""

    @tf.custom_gradient
    def objective(density):
        # The FEM adjoint supplies dJ/dρ. TensorFlow propagates it through the decoder.
        # 有限元伴随法给出目标对密度的梯度，TensorFlow 将其反传至解码器。
        value, derivative, info = problem.evaluate(
            density.numpy().ravel(), optimization_trial=True
        )
        if not np.isfinite(value) or not np.isfinite(derivative).all():
            raise ArithmeticError("Nonfinite FEM objective or adjoint gradient")
        value = tf.constant(value, tf.float32)
        derivative = tf.constant(np.asarray(derivative).reshape(nl, nz), tf.float32)

        def gradient(upstream, _):
            return upstream * derivative

        return (value, tf.constant(info["Q"] > 0)), gradient

    return objective


def optimize(problem, args):
    axis = problem.axis
    if args.decoder == "nodal":
        widths = (8, 4, 2) if args.smoke else (64, 32, 16)
        model = NodalDecoder(args.nl, args.nz, args.seed, coarse_channels=args.channels,
                             channels=widths)
    else:
        model = Decoder(args.nl, args.nz, args.seed, args.channels)
    _ = model()
    objective_op = fem_objective(problem, args.nl, args.nz)

    def forward(beta):
        # Project first. Only the nodal decoder needs a four-corner average.
        # 先做体积投影。节点解码器还需对四个角点的密度取平均，得到单元密度。
        if args.decoder == "nodal":
            density = element_density(fixed_volume_nodes(model(), problem.volume_fraction, beta))
        else:
            density = fixed_volume_elements(model(), problem.volume_fraction, beta)
        density = cone_filter(density, args.filter_radius)
        density *= problem.volume_fraction / (tf.reduce_mean(density) + 1e-12)
        return tf.clip_by_value(density, 1e-6, 1.0)

    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    history = []
    excluded = []
    best = None
    reason = None
    for iteration in range(args.steps):
        beta = (
            1.0
            if iteration < 120
            else 2.0
            if iteration < 240
            else 4.0
            if iteration < 360
            else 8.0
        )
        with tf.GradientTape() as tape:
            density = forward(beta)
            try:
                loss, positive_q = objective_op(density)
                value = float(loss)
                if not np.isfinite(value):
                    raise ArithmeticError("Nonfinite Adam objective")
            except ArithmeticError as exc:
                if best is None:
                    raise
                reason = f"Adam step {iteration}: {exc}"
                break
        gradient = tape.gradient(loss, model.trainable_variables)
        gradient, _ = tf.clip_by_global_norm(gradient, 10.0)
        optimizer.apply_gradients(zip(gradient, model.trainable_variables))
        # Score the pre-update density. Excluding a trial does not undo its Adam step.
        # 用更新前的密度选解。排除不合格的候选点时，保留该步的 Adam 更新。
        history.append(("Adam", value))
        if value <= 0 or not bool(positive_q):
            excluded.append(iteration)
        elif best is None or value < best[0]:
            best = (value, density.numpy().copy(), iteration)
        if iteration % 30 == 0:
            print("CNN-%s %3d f=%.6g" % (axis.upper(), iteration, value), flush=True)

    if best is None:
        raise ArithmeticError("No finite positive objective at positive conductance")
    if reason is not None:
        warnings.warn(
            f"{reason}. Returning the best eligible Adam iterate so far.",
            RuntimeWarning,
        )
    objective, rho, best_iteration = best
    return (
        rho,
        history,
        dict(
            best_stage="Adam",
            best_index=best_iteration,
            objective=objective,
            evaluations=len(history),
            excluded_indices=excluded,
            numerical_stop=reason,
        ),
    )

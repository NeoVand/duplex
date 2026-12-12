"""Stateful AudioVAE: 4 latent frames -> 7,680 samples of mono 48 kHz audio."""

import numpy as np
from onnx import TensorProto as T
from graph import Graph


def front(out, w):
    g = Graph(out, "vocoder-front")
    patch = g.val("patch", [4, 128])
    x = g.op(
        "Add",
        g.op("MatMul", patch, g.f(w.read("post_proj_weight")[:, 0, :].T)),
        g.f(w.read("post_proj_bias")),
    )
    residual = g.linear(x, w, "dec_mi_in", 8)
    x = residual
    for i in range(4):
        p = "dec_mi_lstm."
        h = g.state(f"h{i}", [1, 512])
        c = g.state(f"cell{i}", [1, 512])
        pre = g.op(
            "Add",
            g.op("MatMul", x, g.f(w.read(p + "weight_ih." + str(i)).T)),
            g.f(w.read(p + "bias_ih." + str(i)) + w.read(p + "bias_hh." + str(i))),
        )
        recurrent = g.f(w.read(p + "weight_hh." + str(i)).T)
        seq = []
        for t in range(4):
            gates = g.op("Add", g.slice(pre, 0, t, t + 1), g.op("MatMul", h, recurrent))
            a, b, u, o = [g.slice(gates, 1, k * 512, (k + 1) * 512) for k in range(4)]
            c = g.op(
                "Add",
                g.op("Mul", g.op("Sigmoid", b), c),
                g.op("Mul", g.op("Sigmoid", a), g.op("Tanh", u)),
            )
            h = g.op("Mul", g.op("Sigmoid", o), g.op("Tanh", c))
            seq.append(h)
        g.out(h, f"next_h{i}", [1, 512])
        g.out(c, f"next_cell{i}", [1, 512])
        x = g.op("Concat", *seq, axis=0)
    x = g.linear(g.op("Add", residual, x), w, "dec_mi_out", 8)
    seq = g.op("Concat", g.state("pre", [4, 128]), x, axis=0)
    g.out(x, "next_pre", [4, 128])
    taps = [g.slice(seq, 0, i, i + 4) for i in range(5)]
    y = g.op(
        "Add",
        g.op(
            "MatMul",
            g.op("Concat", *taps, axis=1),
            g.f(w.read("conv_pre_weight").reshape(1536, -1).T),
        ),
        g.f(w.read("conv_pre_bias")),
    )
    g.out(g.reshape(g.trans(y, 1, 0), 1, 1536, 1, 4), "y", [1, 1536, 1, 4])
    return g.finish()


def stage(out, w, si, rate, t):
    g = Graph(out, f"vocoder-{si}")
    ch = 1536 // 2**si
    c = ch // 2
    x = g.val("x", [1, ch, 1, t])

    def history(v, key, count, channels, length):
        past = g.state(key, [1, channels, 1, count])
        seq = g.op("Concat", past, v, axis=3)
        g.out(
            g.slice(seq, 3, length, length + count),
            "next_" + key,
            [1, channels, 1, count],
        )
        return seq

    # A causal transposed convolution with kernel 2*stride is a two-tap
    # polyphase filter. One matrix multiply computes all stride phases.
    v = history(x, "up", 1, ch, t)
    prev = g.reshape(g.trans(g.slice(v, 3, 0, t), 0, 2, 3, 1), t, ch)
    cur = g.reshape(g.trans(x, 0, 2, 3, 1), t, ch)
    up = w.read(f"ups.{si}.weight")
    filt = (
        np.concatenate([up[:, rate:, :], up[:, :rate, :]], axis=2)
        .transpose(1, 0, 2)
        .reshape(rate * c, 2 * ch)
    )
    y = g.linear(g.op("Concat", prev, cur, axis=1), w, "polyphase", bits=8, weight=filt)
    t *= rate
    x = g.op("Add", g.reshape(y, t, c), g.f(w.read(f"ups.{si}.bias")))
    x = g.reshape(g.trans(x, 1, 0), 1, c, 1, t)

    def conv(x, key, prefix, dilation):
        weight = w.read(prefix + ".weight")
        cout, k, _ = weight.shape
        seq = history(x, key, dilation * (k - 1), c, t)
        # Store compact FP16 parameters and compute in FP32, including on GPUs without shader-f16.
        filt = g.op(
            "Cast",
            g.constant(weight.transpose(0, 2, 1)[:, :, None, :].astype(np.float16)),
            to=T.FLOAT,
        )
        args = [seq, filt]
        if prefix + ".bias" in w:
            args.append(g.f(w.read(prefix + ".bias")))
        return g.op("Conv", *args, dilations=[1, dilation], kernel_shape=[1, k])

    def snake(x, key, prefix, filters):
        upf, dnf = filters
        seq = history(x, key + "u", 5, c, t)
        # Two polyphase FIR outputs per channel, then interleave the phases.
        filt = (
            np.stack([upf[:, r::2][:, ::-1] for r in range(2)], axis=1).reshape(
                2 * c, 1, 1, 6
            )
            * 2
        )
        hi = g.op("Conv", seq, g.f(filt), group=c, kernel_shape=[1, 6])
        hi = g.reshape(g.trans(g.reshape(hi, c, 2, t), 0, 2, 1), 1, c, 1, t * 2)
        a = g.f(np.exp(w.read(prefix + ".alpha")).reshape(1, c, 1, 1))
        b = g.f((1 / (np.exp(w.read(prefix + ".beta")) + 1e-9)).reshape(1, c, 1, 1))
        sine = g.op("Sin", g.op("Mul", hi, a))
        hi = g.op("Add", hi, g.op("Mul", b, g.op("Mul", sine, sine)))
        seq = history(hi, key + "d", 11, c, t * 2)
        return g.op(
            "Conv",
            seq,
            g.f(dnf.reshape(c, 1, 1, 12)),
            kernel_shape=[1, 12],
            group=c,
            strides=[1, 2],
        )

    # Fixed Kaiser-windowed sinc used in every residual anti-alias activation.
    n = np.arange(12) - 5.5
    attenuation = 2.285 * 5 * np.pi * 1.2 + 7.95
    beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21)
    window = np.kaiser(12, beta) * 0.5 * np.sinc(0.5 * n)
    fixed = np.broadcast_to((window / window.sum()).astype(np.float32), (c, 12))
    branches = []
    for branch in range(3):
        p = f"resblocks.{si * 3 + branch}."
        h = x
        for i, d in enumerate([1, 3, 5]):
            z = snake(h, f"a{branch}_{i}", p + f"activations.{2 * i}", (fixed, fixed))
            z = conv(z, f"c{branch}_{i}", p + f"convs1.{i}", d)
            z = snake(
                z, f"b{branch}_{i}", p + f"activations.{2 * i + 1}", (fixed, fixed)
            )
            h = g.op("Add", h, conv(z, f"d{branch}_{i}", p + f"convs2.{i}", 1))
        branches.append(h)
    y = g.op("Mul", g.op("Sum", *branches), g.f([1 / 3]))
    if si == 5:
        filters = [
            w.read("activation_post." + key).reshape(c, 12)
            for key in ("up_filter", "dn_filter")
        ]
        y = conv(snake(y, "post", "activation_post", filters), "end", "conv_post", 1)
        g.out(g.reshape(g.op("Clip", y, g.f([-1.0]), g.f([1.0])), t), "pcm", [t])
    else:
        g.out(y, "y", [1, c, 1, t])
    return g.finish()

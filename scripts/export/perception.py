"""Export the published Nemotron encoder for two 80 ms frames per call.

The graph carries convolution and attention history between calls. Positional
projections are constant for this chunk shape and can be folded at export time.
"""

import numpy as np
from graph import Graph


def export_encoder(out, w):
    g = Graph(out, "perception")
    x = g.val("mel", [1, 1, 16, 128])
    for i, (ch, freq) in enumerate([(1, 128), (256, 65), (256, 33)]):
        key = (
            "subsampling.conv_in"
            if not i
            else f"subsampling.layers.{i - 1}.depthwise_conv"
        )
        hist = g.state(f"conv{i}", [1, ch, 1, freq])
        inp = g.op("Concat", hist, x, axis=2)
        g.out(g.slice(inp, 2, -1, 2**31 - 1), "next_" + hist, [1, ch, 1, freq])
        x = g.op(
            "Conv",
            inp,
            g.f(w.read(key + ".weight").transpose(0, 3, 1, 2)),
            g.f(w.read(key + ".bias")),
            strides=[2, 2],
            pads=[0, 2, 0, 1],
            group=ch,
        )
        if i:
            key = f"subsampling.layers.{i - 1}.pointwise_conv"
            x = g.op(
                "Conv",
                x,
                g.f(w.read(key + ".weight").transpose(0, 3, 1, 2)),
                g.f(w.read(key + ".bias")),
            )
        x = g.op("Relu", x)
    x = g.linear(
        g.reshape(g.trans(x, 0, 2, 1, 3), 2, -1), w, "subsampling.linear", bits=8
    )
    pos = np.arange(57, -58, -1)[:, None] / (10000 ** (np.arange(0, 1024, 2) / 1024))
    sinus = (
        np.stack([np.sin(pos), np.cos(pos)], axis=-1)
        .reshape(115, 1024)
        .astype(np.float32)
    )
    for i in range(24):
        key = f"layers.{i}."

        def norm(x, k, key=key):
            return g.norm(x, w, key + k)

        def fc(x, k, key=key):
            return g.linear(x, w, key + k, 8)

        def ff(x, n):
            v = norm(x, f"norm_feed_forward{n}")
            v = fc(
                g.silu(fc(v, f"feed_forward{n}.linear1")), f"feed_forward{n}.linear2"
            )
            return g.op("Add", x, g.op("Mul", v, g.f([0.5])))

        x = ff(x, 1)
        v = norm(x, "norm_self_att")
        q, k, value = [
            g.trans(g.reshape(fc(v, "self_attn." + p + "_proj"), 2, 8, 128), 1, 0, 2)
            for p in ("q", "k", "v")
        ]

        def cached(val, id, i=i):
            hist = g.state(f"{id}{i}", [8, 56, 128])
            full = g.op("Concat", hist, val, axis=1)
            g.out(g.slice(full, 1, 2, 58), "next_" + hist, [8, 56, 128])
            return full

        k, value = cached(k, "k"), cached(value, "v")
        rel = (
            (sinus @ w.read(key + "self_attn.relative_k_proj.weight").T)
            .reshape(115, 8, 128)
            .transpose(1, 2, 0)
        )
        qu, qv = [
            g.op("Add", q, g.f(w.read(key + "self_attn.bias_" + p).reshape(8, 1, 128)))
            for p in ("u", "v")
        ]
        # Relative shift for two query positions: use columns 1..58 for
        # the earlier query, 0..57 for the later query.
        rel_scores = g.op("MatMul", qv, g.f(rel))
        r0 = g.slice(g.slice(rel_scores, 1, 0, 1), 2, 1, 59)
        r1 = g.slice(g.slice(rel_scores, 1, 1, 2), 2, 0, 58)
        s = g.op(
            "Add",
            g.op("MatMul", qu, g.trans(k, 0, 2, 1)),
            g.op("Concat", r0, r1, axis=1),
        )
        a = g.op("Softmax", g.op("Mul", s, g.f([128**-0.5])), axis=-1)
        v = g.reshape(g.trans(g.op("MatMul", a, value), 1, 0, 2), 2, 1024)
        x = g.op("Add", x, fc(v, "self_attn.o_proj"))
        v = norm(x, "norm_conv")

        def point(v, n, key=key):
            name = key + f"conv.pointwise_conv{n}_weight"
            z = g.linear(v, w, name, 8, weight=w.read(name)[:, 0, :])
            if key + f"conv.pointwise_conv{n}_bias" in w:
                z = g.op("Add", z, g.f(w.read(key + f"conv.pointwise_conv{n}_bias")))
            return z

        v = point(v, 1)
        v = g.op(
            "Mul", g.slice(v, 1, 0, 1024), g.op("Sigmoid", g.slice(v, 1, 1024, 2048))
        )
        hist = g.state(f"dw{i}", [1, 1024, 8])
        buf = g.op("Concat", hist, g.reshape(g.trans(v, 1, 0), 1, 1024, 2), axis=2)
        g.out(g.slice(buf, 2, 2, 10), "next_" + hist, [1, 1024, 8])
        args = [buf, g.f(w.read(key + "conv.depthwise_conv_weight").transpose(0, 2, 1))]
        if key + "conv.depthwise_conv_bias" in w:
            args.append(g.f(w.read(key + "conv.depthwise_conv_bias")))
        v = g.trans(g.reshape(g.op("Conv", *args, group=1024), 1024, 2), 1, 0)
        x = g.op("Add", x, point(g.silu(norm(v, "conv.norm")), 2))
        x = norm(ff(x, 2), "norm_out")
    g.out(x, "encoded", [2, 1024])
    return g.finish()

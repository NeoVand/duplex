"""Single-token Dots Qwen2, streaming patch encoder and four-step conditioned flow head."""

import numpy as np
from onnx import TensorProto as T
from graph import Graph


def rope(g, x, axis, width):
    a = g.slice(x, axis, 0, width // 2)
    b = g.slice(x, axis, width // 2, width)
    return g.op(
        "Concat",
        g.op("Sub", g.op("Mul", a, "cos"), g.op("Mul", b, "sin")),
        g.op("Add", g.op("Mul", a, "sin"), g.op("Mul", b, "cos")),
        axis=axis,
    )


def cache(g, x, name, shape, axis, commit=0):
    full = g.op("Concat", g.state(name, shape), x, axis=axis)
    kept = (
        g.op("Concat", name, g.slice(x, axis, 0, commit), axis=axis) if commit else full
    )
    g.out(kept, "next_" + name, ["present" if n == "past" else n for n in shape])
    return full


def llm(out, w, proj, start):
    g = Graph(out, f"talker-llm-{start}")
    x = g.val("x", [1, 1536])
    g.val("cos", [1, 64])
    g.val("sin", [1, 64])
    for i in range(start, start + 4):
        p = f"layers.{i}."
        norm = g.rms(x, g.f(w.read(p + "input_layernorm.weight")))
        a = p + "self_attn."
        q, k, v = [
            g.reshape(g.linear(norm, w, a + key + "_proj"), heads, 128)
            for key, heads in [("q", 12), ("k", 2), ("v", 2)]
        ]
        q = rope(g, q, 1, 128)
        k = cache(
            g, g.reshape(rope(g, k, 1, 128), 2, 1, 128), f"k{i}", [2, "past", 128], 1
        )
        v = cache(g, g.reshape(v, 2, 1, 128), f"v{i}", [2, "past", 128], 1)
        score = g.op("MatMul", g.reshape(q, 2, 6, 128), g.trans(k, 0, 2, 1))
        score = g.op("Softmax", g.op("Mul", score, g.f([128**-0.5])), axis=-1)
        x = g.op(
            "Add",
            x,
            g.linear(g.reshape(g.op("MatMul", score, v), 1, 1536), w, a + "o_proj"),
        )
        norm = g.rms(x, g.f(w.read(p + "post_attention_layernorm.weight")))
        m = p + "mlp."
        h = g.op(
            "Mul",
            g.silu(g.linear(norm, w, m + "gate_proj")),
            g.linear(norm, w, m + "up_proj"),
        )
        x = g.op("Add", x, g.linear(h, w, m + "down_proj"))
    if start < 24:
        g.out(x, "y", [1, 1536])
        return g.finish()
    x = g.rms(x, g.f(w.read("norm.weight")))
    g.out(g.linear(x, proj, "hidden_proj", 8), "hidden", [1, 1024])
    eos = g.linear(g.silu(g.linear(x, proj, "eos_proj.0", 8)), proj, "eos_proj.2", 8)
    g.out(g.op("Softmax", eos, axis=-1), "eos", [1, 2])
    return g.finish()


def encoder(out, w):
    g = Graph(out, "patch-encoder")
    patch = g.val("patch", [4, 128])
    tail = g.state("tail", [1, 128])
    all_x = g.op("Concat", tail, patch, axis=0)
    g.out(g.slice(patch, 0, 3, 4), "next_tail", [1, 128])
    flat = g.reshape(g.slice(all_x, 0, 0, 4), 2, 256)
    x = g.op(
        "Add",
        g.op("MatMul", flat, g.f(w.read("ds_weight").reshape(128, 256).T)),
        g.f(w.read("ds_bias")),
    )
    x = g.linear(x, w, "in_proj", 8)
    mask = g.val("mask", [2, "present"])
    for i in range(24):
        p = f"layers.{i}."
        h = g.rms(x, g.f(w.read(p + "attn_norm.weight")), 1e-5)
        q, k, v = [
            g.trans(g.reshape(g.linear(h, w, p + n + "_proj", 8), 2, 16, 64), 1, 0, 2)
            for n in "qkv"
        ]
        k = cache(g, k, f"k{i}", [16, "past", 64], 1)
        v = cache(g, v, f"v{i}", [16, "past", 64], 1)
        scores = g.op(
            "Add",
            mask,
            g.op("Mul", g.op("MatMul", q, g.trans(k, 0, 2, 1)), g.f([0.125])),
        )
        a = g.op("MatMul", g.op("Softmax", scores, axis=-1), v)
        x = g.op(
            "Add",
            x,
            g.linear(g.reshape(g.trans(a, 1, 0, 2), 2, 1024), w, p + "o_proj", 8),
        )
        h = g.rms(x, g.f(w.read(p + "ffn_norm.weight")), 1e-5)
        x = g.op(
            "Add", x, g.linear(g.silu(g.linear(h, w, p + "fc1", 8)), w, p + "fc2", 8)
        )
    g.out(g.linear(g.reshape(x, 1, 2048), w, "out_proj", 8), "embedding", [1, 1536])
    return g.finish()


def flow(out, w, proj, mods, finals):
    # Each patch uses five tokens. Commit the previous patch and denoise the current four frames.
    g = Graph(out, "flow")
    ctx = g.val("context", [2, 6, 1024])
    noise = g.val("latent", [1, 4, 128])
    stage = g.val("stage", [1], T.INT32)
    mask = g.val("mask", [10, "attend"])
    g.val("cos", [1, 1, 10, 32])
    g.val("sin", [1, 1, 10, 32])
    noise_emb = g.linear(noise, proj, "coordinate_proj", 8)
    x = g.linear(
        g.op("Concat", ctx, g.op("Concat", noise_emb, noise_emb, axis=0), axis=1),
        w,
        "input_layer",
        8,
    )
    one = g.f(np.ones(1024))

    def layernorm(x):
        return g.op("LayerNormalization", x, one, epsilon=1e-5)

    def modulate(x, shift, scale):
        return g.op(
            "Add", shift, g.op("Mul", layernorm(x), g.op("Add", scale, g.f([1.0])))
        )

    def modulation(data, n):
        m = g.reshape(g.op("Gather", g.f(data), stage, axis=0), 2, n, 1024)
        return [g.slice(m, 1, i, i + 1) for i in range(n)]

    for i in range(18):
        p = f"blocks.{i}."
        sa, sca, ga, sf, scf, gf = modulation(mods[:, i], 6)
        h = modulate(x, sa, sca)
        q, k, v = [
            g.trans(
                g.reshape(g.linear(h, w, p + n + "_proj", 8), 2, 10, 16, 64), 0, 2, 1, 3
            )
            for n in "qkv"
        ]
        q = rope(g, g.rms(q, g.f(w.read(p + "q_norm.weight")), 1e-5), 3, 64)
        k = rope(g, g.rms(k, g.f(w.read(p + "k_norm.weight")), 1e-5), 3, 64)
        k = cache(g, k, f"k{i}", [2, 16, "past", 64], 2, 5)
        v = cache(g, v, f"v{i}", [2, 16, "past", 64], 2, 5)
        scores = g.op(
            "Add",
            mask,
            g.op("Mul", g.op("MatMul", q, g.trans(k, 0, 1, 3, 2)), g.f([0.125])),
        )
        h = g.op("MatMul", g.op("Softmax", scores, axis=-1), v)
        h = g.linear(g.reshape(g.trans(h, 0, 2, 1, 3), 2, 10, 1024), w, p + "o_proj", 8)
        x = g.op("Add", x, g.op("Mul", ga, h))
        h = g.linear(modulate(x, sf, scf), w, p + "fc1", 8)
        h = g.op("Gelu", h, approximate="tanh")
        x = g.op("Add", x, g.op("Mul", gf, g.linear(h, w, p + "fc2", 8)))
    shift, scale = modulation(finals, 2)
    y = g.linear(modulate(g.slice(x, 1, 6, 10), shift, scale), w, "output_linear", 8)
    cond, uncond = g.slice(y, 0, 0, 1), g.slice(y, 0, 1, 2)
    velocity = g.op("Add", cond, g.op("Mul", g.f([1.2]), g.op("Sub", cond, uncond)))
    g.out(
        g.op("Add", noise, g.op("Mul", velocity, g.f([1.0 / len(mods)]))),
        "result",
        [1, 4, 128],
    )
    return g.finish()

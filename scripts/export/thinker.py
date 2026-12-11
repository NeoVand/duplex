"""Single-token Qwen3 and Qwen3.5 decoders with explicit streaming caches."""

import numpy as np
from graph import Graph


def attention(g, w, c, x, prefix, idx):
    h, kv, d = (
        c[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    hybrid = c["model_type"] != "qwen3"
    p = prefix + "self_attn."

    def projection(s, n):
        return g.reshape(g.linear(x, w, p + s + "_proj"), n, -1)

    q, k, v = projection("q", h), projection("k", kv), projection("v", kv)
    if hybrid:
        gate = g.op("Sigmoid", g.slice(q, 1, d, 2 * d))
        q = g.slice(q, 1, 0, d)
    rotary = d // 4 if hybrid else d

    def rotate(x, key):
        x = g.rms(x, g.f(w.read(p + key + "_norm.weight")))
        a, b = g.slice(x, 1, 0, rotary // 2), g.slice(x, 1, rotary // 2, rotary)
        r = [
            g.op("Sub", g.op("Mul", a, "cos"), g.op("Mul", b, "sin")),
            g.op("Add", g.op("Mul", a, "sin"), g.op("Mul", b, "cos")),
        ]
        if rotary < d:
            r.append(g.slice(x, 1, rotary, d))
        return g.op("Concat", *r, axis=1)

    q, k = rotate(q, "q"), rotate(k, "k")

    def cache(x, id):
        name = f"{id}{idx}"
        past = g.state(name, [kv, "past", d])
        full = g.op("Concat", past, g.reshape(x, kv, 1, d), axis=1)
        g.out(full, "next_" + name, [kv, "present", d])
        return full

    k, v = cache(k, "k"), cache(v, "v")
    scores = g.op("MatMul", g.reshape(q, kv, h // kv, d), g.trans(k, 0, 2, 1))
    scores = g.op("Softmax", g.op("Mul", scores, g.f([d**-0.5])), axis=-1)
    val = g.reshape(g.op("MatMul", scores, v), h, d)
    if hybrid:
        val = g.op("Mul", val, gate)
    return g.linear(g.reshape(val, 1, h * d), w, p + "o_proj")


def recurrent(g, w, x, prefix, i):
    p = prefix + "linear_attn."

    def proj(key):
        return g.linear(x, w, p + "in_proj_" + key)

    hist = g.state(f"conv{i}", [3, 8192])
    conv = g.op("Concat", hist, proj("qkv"), axis=0)
    g.out(g.slice(conv, 0, 1, 4), "next_" + hist, [3, 8192])
    weights = w.read(p + "conv1d.weight").reshape(8192, 4).T
    z = g.silu(g.op("ReduceSum", g.op("Mul", conv, g.f(weights)), g.i([0]), keepdims=0))
    repeat = g.i(np.repeat(np.arange(16), 2))

    def qk(start, mult):
        v = g.reshape(g.slice(z, 0, start, start + 2048), 16, 128)
        v = g.rms(v, g.f([mult]), 1e-6 / 128)
        return g.op("Gather", v, repeat, axis=0)

    q, k = qk(0, 1 / 128), qk(2048, 128**-0.5)
    v = g.reshape(g.slice(z, 0, 4096, 8192), 32, 128)
    a = g.op("Softplus", g.op("Add", proj("a"), g.f(w.read(p + "dt_bias"))))
    decay = g.reshape(
        g.op("Exp", g.op("Mul", a, g.f(-np.exp(w.read(p + "A_log"))))), 32, 1, 1
    )
    mem = g.state(f"rec{i}", [32, 128, 128])
    prior = g.op("Mul", mem, decay)
    pred = g.reshape(g.op("MatMul", prior, g.reshape(k, 32, 128, 1)), 32, 128)
    diff = g.op(
        "Mul", g.op("Sub", v, pred), g.reshape(g.op("Sigmoid", proj("b")), 32, 1)
    )
    updated = g.op(
        "Add", prior, g.op("Mul", g.reshape(diff, 32, 128, 1), g.reshape(k, 32, 1, 128))
    )
    g.out(updated, "next_" + mem, [32, 128, 128])
    y = g.reshape(g.op("MatMul", updated, g.reshape(q, 32, 128, 1)), 32, 128)
    y = g.rms(y, g.f(w.read(p + "norm.weight")))
    y = g.op("Mul", g.reshape(y, 1, 4096), g.silu(proj("z")))
    return g.linear(y, w, p + "out_proj")


def export_thinker(out, w, c):
    dim = c["hidden_size"]
    hybrid = c["model_type"] != "qwen3"
    rotation = c["head_dim"] // 4 if hybrid else c["head_dim"]
    graphs = []
    for start in range(0, c["num_hidden_layers"], 4):
        g = Graph(out, f"layers-{start}")
        x = g.val("x", [1, dim])
        for trig in ("cos", "sin"):
            g.val(trig, [1, rotation // 2])
        for i in range(start, min(start + 4, c["num_hidden_layers"])):
            p = f"model.layers.{i}."
            v = g.rms(x, g.f(w.read(p + "input_layernorm.weight")))
            v = (
                recurrent(g, w, v, p, i)
                if hybrid and i % 4 != 3
                else attention(g, w, c, v, p, i)
            )
            x = g.op("Add", x, v)
            v = g.rms(x, g.f(w.read(p + "post_attention_layernorm.weight")))
            mlp = p + "mlp."
            v = g.op(
                "Mul",
                g.silu(g.linear(v, w, mlp + "gate_proj")),
                g.linear(v, w, mlp + "up_proj"),
            )
            x = g.op("Add", x, g.linear(v, w, mlp + "down_proj"))
        g.out(x, "y", [1, dim])
        graphs.append(g.finish())
    g = Graph(out, "readout")
    x = g.val("x", [1, dim])
    x = g.rms(x, g.f(w.read("model.norm.weight")))
    g.out(x, "hidden", [1, dim])
    key = "lm_head" if "lm_head.weight" in w else "model.embed_tokens"
    g.out(g.linear(x, w, key), "logits", [1, c["vocab_size"]])
    graphs.append(g.finish())
    # Row-aligned Q8 embeddings allow a single token lookup in file-backed storage.
    with (out / "embeddings.bin").open("wb") as f:
        for row in range(0, c["vocab_size"], 512):
            a = w.matrix("model.embed_tokens", slice(row, row + 512))
            scales = np.maximum(abs(a).max(axis=1, keepdims=True) / 127, 1e-20).astype(
                "<f4"
            )
            q = np.clip(np.rint(a / scales), -127, 127).astype("i1")
            f.write(np.concatenate([scales.view("u1"), q.view("u1")], axis=1).tobytes())
    return graphs

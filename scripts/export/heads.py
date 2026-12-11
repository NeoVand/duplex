"""Export the released audio projector, causal fusion and barge-in heads."""

from graph import Graph


def window(g, w, x, prefix, i):
    p = prefix + str(i) + "."
    bias = w.read(p + "relative_bias")
    h, n = bias.shape
    qkv = g.reshape(g.linear(g.norm(x, w, p + "norm1"), w, p + "qkv", 8), 3, h, 128)
    q, k, v = [g.reshape(g.slice(qkv, 0, j, j + 1), h, 1, 128) for j in range(3)]

    def history(value, tag):
        name = tag + str(i)
        past = g.state(name, [h, n - 1, 128])
        all_values = g.op("Concat", past, value, axis=1)
        g.out(g.slice(all_values, 1, 1, n), "next_" + name, [h, n - 1, 128])
        return all_values

    k, v = history(k, "k"), history(v, "v")
    scores = g.op("Mul", g.op("MatMul", q, g.trans(k, 0, 2, 1)), g.f([128**-0.5]))
    scores = g.op("Add", scores, g.f(bias[:, None, ::-1]))
    a = g.reshape(g.op("MatMul", g.op("Softmax", scores, axis=-1), v), 1, 1024)
    x = g.op("Add", x, g.linear(a, w, p + "out_proj", 8))
    f = g.linear(g.norm(x, w, p + "norm2"), w, p + "linear1", 8)
    return g.op("Add", x, g.linear(g.op("Gelu", f), w, p + "linear2", 8))


def export_heads(out, w, projector, dim):
    g = Graph(out, "fusion")
    encoded = g.val("encoded", [1, 1024])
    text = g.val("text", [1, dim])
    closed = g.val("closed", [1])
    has_audio = g.val("has_audio", [1])
    prime = g.val("prime", [1])
    yielded = g.val("yielded", [1])

    def mix(mask, a, b):
        return g.op("Where", g.op("Greater", mask, g.f([0.5])), a, b)

    text = mix(yielded, g.f(w.read("control_embedding.weight")[0:1]), text)
    p = "audio_proj." if projector is w else ""
    x = g.norm(encoded, projector, p + "norm")
    x = g.op("Gelu", g.linear(x, projector, p + "fc1", 8))
    user = g.op("Mul", g.linear(x, projector, p + "fc2", 8), has_audio)
    carrier = mix(closed, user, text)
    v = g.op(
        "Add",
        g.linear(carrier, w, "fusion.carrier_proj", 8),
        g.linear(user, w, "fusion.user_proj", 8),
    )
    v = mix(prime, g.f(w.read("fusion.window_pad").reshape(1, -1)), v)
    for i in range(2):
        v = window(g, w, v, "fusion.window_transformer.", i)
    v = g.linear(g.norm(v, w, "fusion.norm"), w, "fusion.up_proj", 8)
    open_user = g.op("Mul", user, g.op("Sub", g.f([1]), closed))
    if "fusion.text_rms" in w:
        open_user = g.rms(open_user, g.f(w.read("fusion.text_rms")), 1e-6)
    x = g.op(
        "Add", carrier, g.op("Mul", open_user, g.f(w.read("fusion.open_user_scale")))
    )
    x = g.op("Add", x, g.op("Mul", v, g.f(w.read("fusion.residual_scale"))))
    g.out(x, "y", [1, dim])
    fusion = g.finish()
    g = Graph(out, "yield")
    x = g.val("encoded", [1, 1024])
    hidden = g.val("hidden", [1, dim])
    null = g.val("use_null", [1])
    p = "audio_yield_head."
    hidden = g.op(
        "Where",
        g.op("Greater", null, g.f([0.5])),
        g.f(w.read(p + "null_hidden").reshape(1, -1)),
        hidden,
    )
    x = g.linear(g.norm(x, w, p + "audio_proj.0"), w, p + "audio_proj.1", 8)
    for i in range(4):
        x = window(g, w, x, p + "layers.", i)
    t = g.linear(g.norm(hidden, w, p + "thinker_proj.0"), w, p + "thinker_proj.1", 8)
    x = g.norm(g.op("Concat", t, x, axis=1), w, p + "readout.0")
    x = g.op("Gelu", g.linear(x, w, p + "readout.1", 8))

    # These final small classifiers need full precision.
    def full(v, k):
        return g.op(
            "Add",
            g.op("MatMul", v, g.f(w.read(k + ".weight").T)),
            g.f(w.read(k + ".bias")),
        )

    y = g.op(
        "Add", full(x, p + "readout.3"), g.slice(full(hidden, "control_head"), 1, 0, 1)
    )
    g.out(g.op("Sigmoid", y), "probability", [1, 1])
    return [fusion, g.finish()]

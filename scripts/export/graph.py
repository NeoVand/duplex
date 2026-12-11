"""Build single-step WebGPU graphs with bounded external parameter files."""

import json
import struct

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


class Mapped:
    def __init__(self, path, prefix=""):
        self.raw = np.memmap(path, dtype="uint8", mode="r")
        end = 8 + struct.unpack("<Q", self.raw[:8])[0]
        header = json.loads(self.raw[8:end].tobytes())
        self.table = {
            k.removeprefix(prefix): v for k, v in header.items() if k != "__metadata__"
        }
        self.base = end

    def __contains__(self, name):
        return name in self.table

    def read(self, name, rows=None):
        t = self.table[name]
        dt = {"U32": "<u4", "F16": "<f2", "F32": "<f4", "BF16": "<u2"}[t["dtype"]]
        a = np.ndarray(
            t["shape"],
            dtype=dt,
            buffer=self.raw,
            offset=self.base + t["data_offsets"][0],
        )
        if rows is not None:
            a = a[rows]
        if t["dtype"] == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a

    def matrix(self, name, rows):
        a = self.read(name + ".weight", rows)
        if name + ".scales" in self:
            scales = self.read(name + ".scales", rows)
            biases = self.read(name + ".biases", rows)
            values = (
                (a[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15
            ).astype(np.float32)
            return (
                values.reshape(*scales.shape, 64) * scales[..., None]
                + biases[..., None]
            ).reshape(len(a), -1)
        return a.astype(np.float32)


class Graph:
    def __init__(self, directory, name):
        self.name = name
        self.directory = directory
        self.file = (directory / (name + ".bin")).open("wb")
        self.inputs, self.outputs, self.nodes, self.params = [], [], [], []
        self.states = {}
        self.index = 0

    def val(self, name, shape, dtype=T.FLOAT):
        self.inputs.append(h.make_tensor_value_info(name, dtype, shape))
        return name

    def out(self, x, name, shape, dtype=T.FLOAT):
        self.nodes.append(h.make_node("Identity", [x], [name]))
        self.outputs.append(h.make_tensor_value_info(name, dtype, shape))
        return name

    def state(self, name, shape):
        self.states[name] = shape
        return self.val(name, shape)

    def op(self, op, *args, **kw):
        self.index += 1
        dest = f"_value{self.index}"
        self.nodes.append(h.make_node(op, list(args), [dest], **kw))
        return dest

    def constant(self, array, name=None):
        name = name or f"c{len(self.params)}"
        a = np.ascontiguousarray(array)
        if a.nbytes < 4096:
            self.params.append(nh.from_array(a, name))
        else:
            off = (self.file.tell() + 63) & ~63
            self.file.seek(off)
            self.file.write(a.data)
            t = T(
                name=name,
                data_type=h.np_dtype_to_tensor_dtype(a.dtype),
                dims=a.shape,
                data_location=T.EXTERNAL,
            )
            for key, value in [
                ("location", self.name + ".bin"),
                ("offset", off),
                ("length", a.nbytes),
            ]:
                t.external_data.add(key=key, value=str(value))
            self.params.append(t)
        return name

    def i(self, values):
        return self.constant(np.array(values, np.int64))

    def f(self, values):
        return self.constant(np.array(values, np.float32))

    def reshape(self, x, *dims):
        return self.op("Reshape", x, self.i(dims))

    def slice(self, x, axis, start, end):
        return self.op("Slice", x, self.i([start]), self.i([end]), self.i([axis]))

    def trans(self, x, *axes):
        return self.op("Transpose", x, perm=list(axes))

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def rms(self, x, gain, eps=1e-6):
        sq = self.op("ReduceMean", self.op("Mul", x, x), self.i([-1]), keepdims=1)
        return self.op(
            "Mul",
            self.op("Div", x, self.op("Sqrt", self.op("Add", sq, self.f([eps])))),
            gain,
        )

    def norm(self, x, w, key):
        return self.op(
            "LayerNormalization",
            x,
            self.f(w.read(key + ".weight")),
            self.f(w.read(key + ".bias")),
            epsilon=1e-5,
        )

    def linear(self, x, w, key, bits=4, weight=None):
        if weight is None:
            rows, packed_k = w.table[key + ".weight"]["shape"]
            cols = packed_k * (8 if key + ".scales" in w else 1)
            chunks = (w.matrix(key, slice(i, i + 512)) for i in range(0, rows, 512))
        else:
            rows, cols = weight.shape
            chunks = (weight[i : i + 512] for i in range(0, rows, 512))
        group = 32
        if cols % group:
            raise ValueError((key, cols))
        block_count = cols // group
        data = np.empty((rows, block_count, group * bits // 8), np.uint8)
        scales = np.empty((rows, block_count), np.float32)
        zp = np.empty(
            (rows, (block_count + 1) // 2 if bits == 4 else block_count), np.uint8
        )
        pos = 0
        for chunk in chunks:
            a = chunk.astype(np.float32).reshape(-1, block_count, group)
            lo = np.minimum(0, a.min(axis=-1))
            hi = np.maximum(0, a.max(axis=-1))
            scale = (hi - lo) / (2**bits - 1)
            scale[scale == 0] = 1
            zeros = np.clip(np.rint(-lo / scale), 0, 2**bits - 1).astype(np.uint8)
            q = np.clip(
                np.rint(a / scale[..., None]) + zeros[..., None], 0, 2**bits - 1
            ).astype(np.uint8)
            if bits == 4:
                q = q[..., ::2] | (q[..., 1::2] << 4)
                if block_count % 2:
                    zeros = np.pad(zeros, ((0, 0), (0, 1)))
                zeros = zeros[:, ::2] | (zeros[:, 1::2] << 4)
            n = len(a)
            data[pos : pos + n], scales[pos : pos + n], zp[pos : pos + n] = (
                q,
                scale,
                zeros,
            )
            pos += n
        y = self.op(
            "MatMulNBits",
            x,
            self.constant(data),
            self.constant(scales.ravel()),
            self.constant(zp.ravel()),
            domain="com.microsoft",
            K=cols,
            N=rows,
            bits=bits,
            block_size=group,
            accuracy_level=4,
        )
        if key + ".bias" in w:
            y = self.op("Add", y, self.f(w.read(key + ".bias")))
        return y

    def finish(self):
        self.file.close()
        graph = h.make_graph(
            self.nodes, self.name, self.inputs, self.outputs, self.params
        )
        model = h.make_model(
            graph,
            opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        (self.directory / (self.name + ".onnx")).write_bytes(model.SerializeToString())
        return {"name": self.name, "states": self.states}

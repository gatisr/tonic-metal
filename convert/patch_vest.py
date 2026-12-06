"""Make vector_estimator bucket-safe: fill padded latent frames with the last valid frame.

Every ConvNeXt dwconv in vector_estimator pads with mode=edge (replicate). At the exact length
that replicates frame L-1; in a zero-padded bucket the conv reads zeros instead, which is the
boundary leak CONVERSION.md measured. Before each edge Pad we rewrite its (already masked)
input x as x + last * (1 - mask), where last is frame L-1 picked with a one-hot from
latent_mask (elementwise + ReduceSum only, so it stays on the ANE).

    python patch_vest.py   # -> models/vector_estimator_bucketsafe.onnx (convert_model.py patches in memory)
"""
import onnx
from onnx import helper, numpy_helper
import numpy as np

from common import METAL, ONNX_DIR

OUT = METAL / "models/vector_estimator_bucketsafe.onnx"  # for ORT experiments only


def patch(m: onnx.ModelProto) -> int:
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    new = []
    c = lambda name, arr: g.initializer.append(numpy_helper.from_array(np.asarray(arr), name))
    c("bs_one", np.array(1.0, dtype=np.float32))
    c("bs_axes", np.array([2], dtype=np.int64))
    c("bs_zero_frame", np.zeros((1, 1, 1), dtype=np.float32))
    # onehot[t] = mask[t] - mask[t+1]: 1 only at the last valid frame.
    new += [
        helper.make_node("Slice", ["latent_mask", "bs_start1", "bs_end_max", "bs_axes"], ["bs_m_next0"]),
        helper.make_node("Concat", ["bs_m_next0", "bs_zero_frame"], ["bs_m_next"], axis=2),
        helper.make_node("Sub", ["latent_mask", "bs_m_next"], ["bs_onehot"]),
        helper.make_node("Sub", ["bs_one", "latent_mask"], ["bs_inv_mask"]),
    ]
    c("bs_start1", np.array([1], dtype=np.int64))
    c("bs_end_max", np.array([np.iinfo(np.int64).max], dtype=np.int64))

    count = 0
    for node in list(g.node):
        if node.op_type != "Pad":
            continue
        mode = next((a.s for a in node.attribute if a.name == "mode"), b"constant")
        if mode != b"edge":
            continue
        x = node.input[0]
        mul = prod[x]
        assert mul.op_type == "Mul", f"{node.name}: expected masked input, got {mul.op_type}"
        p = f"bs{count}_"
        new += [
            helper.make_node("Mul", [x, "bs_onehot"], [p + "xo"]),
            helper.make_node("ReduceSum", [p + "xo", "bs_axes"], [p + "last"], keepdims=1),
            helper.make_node("Mul", [p + "last", "bs_inv_mask"], [p + "fill"]),
            helper.make_node("Add", [x, p + "fill"], [p + "x"]),
        ]
        node.input[0] = p + "x"
        count += 1
    # Topological order: place each new node just before its first consumer.
    nodes = list(g.node)
    by_out = {o: n for n in new for o in n.output}
    ordered, placed = [], set()

    def place(n):
        if id(n) in placed:
            return
        for i in n.input:
            if i in by_out:
                place(by_out[i])
        placed.add(id(n))
        ordered.append(n)

    for n in nodes:
        for i in n.input:
            if i in by_out:
                place(by_out[i])
        ordered.append(n)
    del g.node[:]
    g.node.extend(ordered)
    return count


if __name__ == "__main__":
    m = onnx.load(str(ONNX_DIR / "vector_estimator.onnx"))
    n = patch(m)
    onnx.checker.check_model(m)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(OUT))
    print(f"patched {n} edge Pads -> {OUT}")

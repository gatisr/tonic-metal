import sys, collections, onnx
from onnx import shape_inference
p = sys.argv[1]
m = onnx.load(p, load_external_data=False)
print("ir_version:", m.ir_version, "producer:", m.producer_name, m.producer_version)
print("opsets:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
def tshape(v):
    t = v.type.tensor_type
    dims = [(d.dim_param or d.dim_value) for d in t.shape.dim]
    return f"{v.name} {onnx.TensorProto.DataType.Name(t.elem_type)} {dims}"
print("INPUTS:");  [print("  ", tshape(v)) for v in m.graph.input]
print("OUTPUTS:"); [print("  ", tshape(v)) for v in m.graph.output]
c = collections.Counter(n.op_type for n in m.graph.node)
print("nodes:", len(m.graph.node))
print("ops:", dict(sorted(c.items(), key=lambda x: -x[1])))
dt = collections.Counter(onnx.TensorProto.DataType.Name(i.data_type) for i in m.graph.initializer)
print("initializer dtypes:", dict(dt))

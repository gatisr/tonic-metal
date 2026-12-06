"""Proof of which compute device Core ML actually assigns each vocoder op to."""
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from common import METAL

src = METAL / "models/coreml/Vocoder_L128_fp16.mlpackage"
compiled = ct.models.MLModel(str(src)).get_compiled_model_path()
print("compiled:", compiled)

for units in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_ONLY):
    plan = MLComputePlan.load_from_path(path=str(compiled), compute_units=units)
    counts, cost = {}, {}
    for op in plan.model_structure.program.functions["main"].block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u is None:
            counts["(const)"] = counts.get("(const)", 0) + 1
            continue
        n = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        counts[n] = counts.get(n, 0) + 1
        c = plan.get_estimated_cost_for_mlprogram_operation(op)
        if c is not None:
            cost[n] = cost.get(n, 0.0) + c.weight
    print(f"{units}: ops per preferred device {counts}")
    print(f"    estimated cost share {({k: round(v, 3) for k, v in cost.items()})}")

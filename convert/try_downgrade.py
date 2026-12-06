"""Rejected path evidence: the vocoder's opset can't be downgraded for onnx2torch (see CONVERSION.md)."""
import onnx
from onnx import version_converter
from common import ONNX_DIR
src = onnx.load(str(ONNX_DIR/"vocoder.onnx"))
for target in (17, 16, 15):
    try:
        m = version_converter.convert_version(src, target)
        onnx.checker.check_model(m, full_check=False)
        print(f"opset {target}: OK")
    except Exception as e:
        print(f"opset {target}: FAILED {type(e).__name__}: {str(e)[:300]}")

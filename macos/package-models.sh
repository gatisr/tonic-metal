#!/bin/bash
# Packs the CoreML models into the release assets the app downloads on first start:
#   macos/package-models.sh [models dir] [out dir]  ->  coreml-fp16.zip, coreml-fp32.zip
set -euo pipefail
cd "$(dirname "$0")/.."
models="${1:-models}"
out="${2:-build}"
mkdir -p "$out"

for p in fp16 fp32; do
  stage=$(mktemp -d)
  cp -R "$models/coreml/VectorEstimator_$p.mlpackage" "$models/coreml/Vocoder_$p.mlpackage" "$stage/"
  cat > "$stage/NOTICE-models.txt" <<'EOF'
CoreML conversion of the Supertonic 3 model weights.
License: BigScience OpenRAIL-M, including its use restrictions:
https://huggingface.co/supertone-oss-archive/supertonic-3
EOF
  rm -f "$out/coreml-$p.zip"
  ditto -c -k --norsrc "$stage" "$out/coreml-$p.zip"
  rm -rf "$stage"
  echo "-> $out/coreml-$p.zip"
done

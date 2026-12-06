#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    printf '[ERROR] CUDA is not available. An NVIDIA GPU is required.\n' >&2
    exit 1
fi

sm_major="$(python3 -c 'import torch; print(torch.cuda.get_device_capability(0)[0])')"
if (( sm_major < 7 )); then
    printf '[ERROR] N-Body Tensor Core exports require SM 7.0 or newer.\n' >&2
    exit 1
fi

sizes=(256 512 1024 2048 4096 8192)
datatypes=(fp32 fp16)
if (( sm_major >= 8 )); then
    datatypes+=(bf16)
fi

for size in "${sizes[@]}"; do
    for datatype in "${datatypes[@]}"; do
        printf '\n[INFO] Creating N-Body model %s (%s)\n' "$size" "$datatype"
        python3 "$script_dir/nbodyConversion.py" "$size" "$datatype"
    done
done

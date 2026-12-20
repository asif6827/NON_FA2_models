#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
for run in Reasoning360_sys_B_vpa_from_Base_think_mraza_v{1,2}; do
    echo "Submitting Qwen3-0.6B for $run"
    (cd "$BASE_DIR/$run" && bash ./submit_job_qwen3_06B_MLXL.sh)
done

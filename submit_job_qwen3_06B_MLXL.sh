#!/bin/bash
set -euo pipefail


BASE_DIR="$(cd "$(dirname "$0")" && pwd)"



echo "Submitting Reasoning360_sys_B_vpa_from_Chkpt_think_mraza_v3 on H200 with Qwen3-0.6B..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Chkpt_think_mraza_v3"
bash ./submit_job_qwen3_06B_MLXL.sh

echo "Submitting Reasoning360_sys_B_vpa_from_Chkpt_think_mraza_v4 on H200 with Qwen3-0.6B..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Chkpt_think_mraza_v4"
bash ./submit_job_qwen3_06B_MLXL.sh

echo "All submission commands executed."

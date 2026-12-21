#!/bin/bash
set -euo pipefail


BASE_DIR="$(cd "$(dirname "$0")" && pwd)"



echo "Submitting Reasoning360_sys_B_vpa_SPRING_think_mraza on H200 with Qwen3-0.6B..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_think_mraza"
bash ./submit_job_qwen3-0.6B_MLXL_H200.sh
echo "code submitted. Done"




echo "Submitting Reasoning360_sys_B_vpa_from_Base_think_mraza_v1..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_mraza_v1"
bash ./submit_job_qwen3_06B_MLXL.sh
echo "code submitted. Done"




echo "Submitting Reasoning360_sys_B_vpa_from_Base_think_mraza_v2..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_mraza_v2"
bash ./submit_job_qwen3_06B_MLXL.sh
echo "code submitted. Done"



echo "All submission commands executed."

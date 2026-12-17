#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
system=Reasoning360_sys_B_vpa_SPRING_think_asifali_tokens
mkdir -p "/export/alt-insight/NON_FA2_models/$system/all_logs"
script=./scripts_qwen3-1.7B/train/Parsed_v2/MLXL_1_1shot_H200_zebra_rl_fsdp_parsed_v2.sh
limits=()
for ((cap=4096; cap<=30000; cap+=1024)); do
    limits+=("$cap")
done
# Include the requested endpoint after 29696.
limits+=(30000)
echo "Response limits: ${limits[*]}"
sbatch --array="0-$((${#limits[@]} - 1))%1" "$script" 0.8 0.0 gt 80 3 0.8 0.2 80 "$system" \
    mlxl_train_mlxl_test_1_parsed_v6a_MLXL ZebraPuzzle_to_guru_parsed_v6a_MLXL/mlxl_train_mlxl_test "${limits[@]}"

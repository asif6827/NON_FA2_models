#!/bin/bash

#echo " I am only this..!"

#if false; then
cd "$(dirname "$0")" || exit 1
if [[ ! "${LLAMA_SPRING_CHECKPOINT:-}" =~ ^/export/alt-insight/NON_FA2_models/Reasoning360_sys_B_vpa_SPRING_llama3_mraza/checkpoints/[^/]+/[^/]+/global_step_[0-9]+$ || ! -d "$LLAMA_SPRING_CHECKPOINT/actor" ]]; then
    echo "Set LLAMA_SPRING_CHECKPOINT to the Llama SPRING global_step_N directory containing actor/." >&2
    exit 1
fi
export LLAMA_SPRING_CHECKPOINT
mkdir -p "/export/alt-insight/NON_FA2_models/Reasoning360_sys_B_vpa_from_Chkpt_llama3_mraza_v3/all_logs" || exit 1

ACRONYM="MLXL"
echo "Submitting Training job A100 + GT"
TRAIN_TEMP_LIST=(0.8)
TEST_TEMP_LIST=(0.0)
SCORING_LIST=("gt")
EPOCH_LIST=(150)
TEST_LIST=(3)
ACC_W_LIST=(0.8)
Z3_W_LIST=(0.2)
SWITCH_EPOCH_LIST=(150)
SYSTEM_NAME_LIST=("Reasoning360_sys_B_vpa_from_Chkpt_llama3_mraza_v3")
EVAL_PATH_LIST=("mlxl_train_mlxl_test_1_parsed_v_pa_v1_llama_${ACRONYM}")
DATA_PATH_LIST=("ZebraPuzzle_to_guru_parsed_v_pa_v1_llama_${ACRONYM}/mlxl_train_mlxl_test")



SLURM_SCRIPT_A100="./scripts_llama3_3B/train/Parsed_v2/${ACRONYM}_1_1shot_A100_zebra_rl_fsdp_parsed_v2_test.sh"
for i in "${!TRAIN_TEMP_LIST[@]}"; do
    TRAIN_TEMP=${TRAIN_TEMP_LIST[$i]}
    TEST_TEMP=${TEST_TEMP_LIST[$i]}
    SCORING_METHOD=${SCORING_LIST[$i]}
    EPOCH=${EPOCH_LIST[$i]}
    TEST_FREQUENCY=${TEST_LIST[$i]}
    ACC_W=${ACC_W_LIST[$i]}
    Z3_W=${Z3_W_LIST[$i]}
    SWITCH_EPOCH=${SWITCH_EPOCH_LIST[$i]}
    SYSTEM_NAME=${SYSTEM_NAME_LIST[$i]}
    EVAL_PATH=${EVAL_PATH_LIST[$i]}
    DATA_PATH=${DATA_PATH_LIST[$i]}

    echo "Submitting job: TRAIN-TEMP=$TRAIN_TEMP, TEST-TEMP=$TEST_TEMP, SCORING-METHOD=$SCORING_METHOD, EPOCH=$EPOCH, TEST-FREQUENCY=$TEST_FREQUENCY,
    ACC_W=$ACC_W, Z3_W=$Z3_W, EPOCH_SWITCH=$SWITCH_EPOCH SYSTEM_NAME=$SYSTEM_NAME EVAL_PATH=$EVAL_PATH DATA_PATH=$DATA_PATH"
    sbatch $SLURM_SCRIPT_A100 $TRAIN_TEMP $TEST_TEMP $SCORING_METHOD $EPOCH $TEST_FREQUENCY $ACC_W $Z3_W $SWITCH_EPOCH $SYSTEM_NAME $EVAL_PATH $DATA_PATH || exit 1
done
echo "All jobs submitted A100."
#fi



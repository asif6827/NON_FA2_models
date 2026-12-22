# Sourced by the submitter and by the Slurm job before Ray starts.
case "$1" in
    17B)
        SPRING_STEP=/export/alt-insight/NON_FA2_models/Reasoning360_sys_B_vpa_SPRING_think_asifali/checkpoints/Sys_B_v1_Qwen3_1p7B_MLXL_1_1shot_H200/job-id-501497-time-20261213-071340-Qwen3-1.7B/global_step_36
        ;;
    06B)
        SPRING_STEP="${SPRING_06B_CHECKPOINT:-}"
        if [[ -z "$SPRING_STEP" || "$SPRING_STEP" == *Qwen3-1.7B* ]]; then
            echo "Set SPRING_06B_CHECKPOINT to the Qwen3-0.6B SPRING global_step directory." >&2
            return 1
        fi
        ;;
    *) echo "Unknown SPRING model size: $1" >&2; return 1 ;;
esac
SPRING_STEP="${SPRING_STEP%/}"
if [[ ! "$SPRING_STEP" =~ ^/.*/global_step_[0-9]+$ ]]; then
    echo "Expected an absolute SPRING global_step directory: $SPRING_STEP" >&2
    return 1
fi
for rank in 0 1 2 3; do
    for component in model optim extra_state; do
        shard="$SPRING_STEP/actor/${component}_world_size_4_rank_${rank}.pt"
        if [[ ! -r "$shard" || ! -s "$shard" ]]; then
            echo "Missing, unreadable or empty SPRING checkpoint shard: $shard" >&2
            return 1
        fi
    done
done

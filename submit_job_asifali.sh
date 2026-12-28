#!/bin/bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

# Uncomment the echo, cd and bash lines for each job to submit.

# ==================== Qwen3-4B-Thinking-2507 ====================

echo "Submitting Qwen3-4B Thinking SPRING on H200..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_think_asifali"
bash ./submit_job_qwen3-4B_MLXL_H200.sh

echo "Submitting Qwen3-4B Thinking From Base V1 on H200..."
cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_asifali_v1"
bash ./submit_job_qwen3_4B_MLXL.sh

# ==================== Qwen3-1.7B ====================

# echo "Submitting Qwen3-1.7B on H200 for Reasoning360_sys_B_vpa_from_Base_think_asifali_v1..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_asifali_v1"
# bash ./submit_job_qwen3_17B_MLXL.sh

# echo "Submitting Qwen3-1.7B on H200 for Reasoning360_sys_B_vpa_from_Base_think_asifali_v2..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_asifali_v2"
# bash ./submit_job_qwen3_17B_MLXL.sh

# echo "Submitting Qwen3-1.7B on H200 for Reasoning360_sys_B_vpa_SPRING_think_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_think_asifali"
# bash ./submit_job_qwen3-1.7B_MLXL_H200.sh

# echo "Submitting Qwen3-1.7B on A100 for Reasoning360_sys_B_vpa_SPRING_think_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_think_asifali"
# bash ./submit_job_qwen3-1.7B_MLXL_A100.sh

# echo "Submitting Qwen3-1.7B on H200 for Reasoning360_sys_B_vpa_from_Base_non_think_asifali_v0..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_non_think_asifali_v0"
# bash ./submit_job_qwen3_17B_MLXL_H200.sh

# echo "Submitting Qwen3-1.7B on H200 for Reasoning360_sys_B_vpa_SPRING_non_think_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_non_think_asifali"
# bash ./submit_job_qwen3-1.7B_MLXL_H200.sh

# echo "Submitting Qwen3-1.7B on A100 for Reasoning360_sys_B_vpa_from_Base_non_think_asifali_v0..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_non_think_asifali_v0"
# bash ./submit_job_qwen3_17B_MLXL_A100.sh

# echo "Submitting Qwen3-1.7B on A100 for Reasoning360_sys_B_vpa_SPRING_non_think_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_non_think_asifali"
# bash ./submit_job_qwen3-1.7B_MLXL_A100.sh

# ==================== Qwen3-0.6B ====================

# echo "Submitting Qwen3-0.6B on H200 for Reasoning360_sys_B_vpa_from_Base_think_asifali_v1..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_asifali_v1"
# bash ./submit_job_qwen3_06B_MLXL.sh

# echo "Submitting Qwen3-0.6B on H200 for Reasoning360_sys_B_vpa_from_Base_think_asifali_v2..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_from_Base_think_asifali_v2"
# bash ./submit_job_qwen3_06B_MLXL.sh

# ==================== DeepSeek-R1-Distill-Qwen-1.5B ====================

# echo "Submitting DeepSeek-R1-Distill-Qwen-1.5B on H200 for Reasoning360_sys_B_vpa_SPRING_deepseek_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_deepseek_asifali"
# bash ./submit_job_deepseek_r1_1.5B_MLXL_H200.sh

# echo "Submitting DeepSeek-R1-Distill-Qwen-1.5B on A100 for Reasoning360_sys_B_vpa_SPRING_deepseek_asifali..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_deepseek_asifali"
# bash ./submit_job_deepseek_r1_1.5B_MLXL_A100.sh

# ==================== Llama-3.2-3B-Instruct ====================

# echo "Submitting Llama-3.2-3B-Instruct SPRING on H200..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_llama3_asifali"
# bash ./submit_job_llama3_3B_MLXL_H200.sh

# echo "Submitting Llama-3.2-3B-Instruct SPRING on A100..."
# cd "$BASE_DIR/Reasoning360_sys_B_vpa_SPRING_llama3_asifali"
# bash ./submit_job_llama3_3B_MLXL_A100.sh

# ==================== Cancel running Slurm jobs ====================
# Replace the example IDs with one or more space-separated IDs and uncomment the last line.
# For cancellation alone, keep all submission blocks commented out.
cancel_running_job() {
    local job_id owner jobs
    [[ $# -gt 0 ]] || { echo "Missing job ID" >&2; return 1; }
    for job_id in "$@"; do
        if [[ ! "$job_id" =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid job ID: $job_id. No cancellations requested." >&2
            return 1
        fi
    done
    owner=$(id -un) || return 1
    jobs=$(squeue --noheader --user="$owner" --states=RUNNING --format="%i %u %T") || return 1
    local -a running=()
    for job_id in "$@"; do
        if grep -Fxq -- "$job_id $owner RUNNING" <<< "$jobs"; then
            running+=("$job_id")
        else
            echo "Skipped $job_id. No matching running job owned by $owner."
        fi
    done
    if (( ${#running[@]} )); then
        scancel --user="$owner" --state=RUNNING "${running[@]}" || return 1
        echo "Cancellation requested for running jobs: ${running[*]}"
    fi
}



# Hold and release only your own pending jobs.
manage_pending_jobs() {
    local action="$1" owner jobs job_id reason status=0
    shift
    [[ "$action" == hold || "$action" == release ]] || return 1
    [[ $# -gt 0 ]] || { echo "Missing job ID" >&2; return 1; }
    for job_id in "$@"; do
        if [[ ! "$job_id" =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid job ID: $job_id. No changes requested." >&2
            return 1
        fi
    done
    owner=$(id -un) || return 1
    jobs=$(squeue --noheader --user="$owner" --states=PENDING --format="%i %u %T %r") || return 1
    for job_id in "$@"; do
        reason=$(awk -v job="$job_id" -v user="$owner" '$1 == job && $2 == user && $3 == "PENDING" {print $4; exit}' <<< "$jobs")
        if [[ -z "$reason" || "$reason" == JobHeldAdmin ]]; then
            echo "Skipped $job_id. No eligible pending job."
        elif [[ "$action" == release && "$reason" != JobHeldUser ]]; then
            echo "Skipped $job_id. No user hold."
        elif [[ "$action" == hold && "$reason" == JobHeldUser ]]; then
            echo "Skipped $job_id. Already held."
        elif scontrol "$action" "$job_id"; then
            echo "Requested $action for job $job_id."
        else
            echo "Failed to $action job $job_id." >&2
            status=1
        fi
    done
    return "$status"
}

# List each ID once here instead of repeating it in the separate sections.
hold_or_cancel_jobs() {
    local hold_status=0
    # Check pending first, then re-query running jobs in case one just started.
    manage_pending_jobs hold "$@" || hold_status=$?
    cancel_running_job "$@" || return 1
    return "$hold_status"
}

# ==================== Hold pending or cancel running ====================
# hold_or_cancel_jobs 123456 123457 123458

# ==================== Cancel submitted jobs ====================
# cancel_running_job 123456 123457 123458

# ==================== Hold pending jobs ====================
hold_jobs() { manage_pending_jobs hold "$@"; }
# hold_jobs 123456 123457 123458

# ==================== Release user-held jobs ====================
release_jobs() { manage_pending_jobs release "$@"; }
# release_jobs 123456 123457 123458

echo "All commands safely executed"

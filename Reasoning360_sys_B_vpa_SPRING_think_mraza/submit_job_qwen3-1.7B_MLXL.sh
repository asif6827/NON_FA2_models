#!/bin/bash
# Keep existing H200 submission commands working.
exec bash "$(dirname "$0")/submit_job_qwen3-1.7B_MLXL_H200.sh" "$@"

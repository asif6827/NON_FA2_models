#!/bin/bash -l
#SBATCH -J Download-Llama-3.2-3B-Instruct
#SBATCH -p gpu-all
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 16GB
#SBATCH --output=./all_logs/%j-%x-slurm.out
#SBATCH --error=./all_logs/%j-%x-slurm.err

set -e
source activate zebrapuzzles
# Keep login credentials in the user's own Hugging Face home.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python ./scripts_data_etc/download_hub_LLama3_3B.py

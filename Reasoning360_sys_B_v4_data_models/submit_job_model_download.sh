#!/bin/bash

#echo " I am only this..!"


#echo "Data Pre-Processing Runing"
#sbatch ./data_preprocess/logic/v6a/data_preprocess_parsed_v6a_ALL.sh


set -e
cd "$(dirname "$0")"
mkdir -p ./all_logs
case "${1:-llama}" in
    llama)
        if [[ "${2:-}" == "--prompt-token" ]]; then
            set +x
            read -r -s -p "Hugging Face read token: " HF_TOKEN
            printf '\n' >&2
            [[ -n "$HF_TOKEN" ]] || { echo "Empty token. Job not submitted." >&2; exit 1; }
            export HF_TOKEN
        fi
        sbatch --export=ALL ./scripts_data_etc/download_hub_llama.sh
        ;;
    deepseek) sbatch ./scripts_data_etc/download_hub_deepseek.sh ;;
    *) echo "Usage: bash $0 [llama [--prompt-token]|deepseek]" >&2; exit 2 ;;
esac

#sbatch ./scripts_data_etc/download_hub_qwen.sh
#sbatch ./scripts_data_etc/download_hub_MiniCPM.sh
#sbatch ./scripts_data_etc/download_hub_SmolLM3_3B.sh
#sbatch ./scripts_data_etc/download_hub_gemma.sh
#sbatch ./scripts_data_etc/download_hub_Phi4.sh
#sbatch ./scripts_data_etc/download_hub_EXAONE.sh


#echo "Model Downloading...!"
#sbatch ./scripts_data_etc/download_hub_ibex.sh



#cho "Data Pre-Processing Runing"
#sbatch ./data_preprocess/logic/data_preprocess_parsed_v7.sh


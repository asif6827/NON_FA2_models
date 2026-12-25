#!/bin/bash

#echo " I am only this..!"


mkdir -p ./all_logs

#echo "Data Processing script Running..!"
#sbatch ./data_preprocess/logic/v6a/data_preprocess_parsed_v6a_ALL.sh


#echo "Data Processing script Running..!"
#sbatch ./data_preprocess/logic/v7/data_preprocess_parsed_v7.sh


#echo "Data Processing script Running..!"
#sbatch ./data_preprocess/logic/v6b/data_preprocess_parsed_v6b.sh


#echo "Data Processing script Running..!"
#sbatch ./data_preprocess/logic/v7b/data_preprocess_parsed_v7b.sh


#echo "Data Processing script Running..!"
#sbatch ./data_preprocess/logic/v8b/data_preprocess_parsed_v8b.sh


#echo "Data Processing script v2 Running..!"
#sbatch ./data_preprocess/logic/v3task_v2/data_preprocess_parsed_v3task_v2.sh


#echo "Data Processing script v3 Running..!"
#sbatch ./data_preprocess/logic/v3task_v3/data_preprocess_parsed_v3task_v3.sh


#echo "Data Processing script v4 Running..!"
#sbatch ./data_preprocess/logic/v3task_v4/data_preprocess_parsed_v3task_v4.sh


#echo "Data Processing script v5 Running..!"
#sbatch ./data_preprocess/logic/v3task_v5/data_preprocess_parsed_v3task_v5.sh


#echo "Data Pre-Processing Runing"
#sbatch ./data_preprocess/logic/v6a/data_preprocess_parsed_v6a_ALL.sh


#echo "Data Processing script v_pa_v1 Running..!"
#sbatch ./data_preprocess/logic/v_pa_v1/data_preprocess_parsed_v_pa_v1.sh


# echo "Data Processing script v_pa_v2 Running..!"
# sbatch ./data_preprocess/logic/v_pa_v2/data_preprocess_parsed_v_pa_v2.sh


# echo "Submitting DeepSeek preprocessing for v_pa_v1_ds"
# sbatch ./data_preprocess/logic/v_pa_v1_ds/data_preprocess_parsed_v_pa_v1_ds.sh

# echo "Submitting SPRING preprocessing for DeepSeek v6a_ds"
# sbatch ./data_preprocess/logic/v6a_ds/data_preprocess_parsed_v6a_ds.sh

# echo "Submitting Llama-3.2-3B-Instruct preprocessing for v6a_llama"
# sbatch ./data_preprocess/logic/v6a_llama/data_preprocess_parsed_v6a_llama.sh || exit 1

# echo "Submitting Llama-3.2-3B-Instruct preprocessing for v_pa_v1_llama"
# sbatch ./data_preprocess/logic/v_pa_v1_llama/data_preprocess_parsed_v_pa_v1_llama.sh || exit 1

echo "Submitting Qwen3 preprocessing for v_pa_v3"
sbatch ./data_preprocess/logic/v_pa_v3/data_preprocess_parsed_v_pa_v3.sh || exit 1

#!/bin/bash -l
#SBATCH -J Download-DeepSeek-R1-1.5B
#SBATCH -p gpu-all
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 16GB
#SBATCH --output=./all_logs/%j-%x-slurm.out
#SBATCH --error=./all_logs/%j-%x-slurm.err

set -e
source activate zebrapuzzles
export HF_HOME=/export/alt-insight/HF_cache
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME"

python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

model = "DeepSeek-R1-Distill-Qwen-1.5B"
target = Path(os.environ["HF_HOME"]) / model
snapshot_download(repo_id=f"deepseek-ai/{model}", local_dir=str(target))

for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
    path = target / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty file: {path}")
if not any(p.stat().st_size for p in target.glob("*.safetensors")):
    raise SystemExit(f"No model weights found in {target}")
print(f"DeepSeek downloaded to {target}")
PY

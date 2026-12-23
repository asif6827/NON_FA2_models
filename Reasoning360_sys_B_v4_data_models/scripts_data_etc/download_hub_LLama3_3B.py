"""Download the Transformers checkpoint using the submitting user's HF credentials."""
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

model = "Llama-3.2-3B-Instruct"
target = Path("/export/alt-insight/HF_cache") / model
snapshot_download(
    repo_id=f"meta-llama/{model}",
    local_dir=str(target),
    token=os.environ.get("HF_TOKEN") or True,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "LICENSE*", "USE_POLICY*"],
    ignore_patterns=["original/*"],
)

required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
index = target / "model.safetensors.index.json"
if index.is_file():
    weights = set(json.loads(index.read_text())["weight_map"].values())
    if not weights:
        raise RuntimeError("Empty model weight index")
    required.update(weights)
else:
    required.add("model.safetensors")

for name in sorted(required):
    path = target / name
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"Missing or empty checkpoint file: {path}")
print(f"Model and tokenizer available at {target}")

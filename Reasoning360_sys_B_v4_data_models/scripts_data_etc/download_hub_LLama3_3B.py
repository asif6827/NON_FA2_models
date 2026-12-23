"""Download the Transformers checkpoint using the submitting user's HF credentials."""
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download


# Replace only on the server. Never commit a real token.
HF_LOGIN_TOKEN = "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"

# Fall back to the environment, private file, or saved login when unset.
token_file = Path.home() / ".config" / "reasoning360" / "hf_token"
hf_token = HF_LOGIN_TOKEN.strip()
if not hf_token or hf_token.startswith("PASTE_"):
    hf_token = os.environ.get("HF_TOKEN", "").strip()
if not hf_token and token_file.is_file():
    if token_file.stat().st_mode & 0o077:
        raise SystemExit(f"Restrict token file access first: chmod 600 {token_file}")
    hf_token = token_file.read_text().strip()

model = "Llama-3.2-3B-Instruct"
target = Path("/export/alt-insight/HF_cache") / model
snapshot_download(
    repo_id=f"meta-llama/{model}",
    local_dir=str(target),
    token=hf_token or True,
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

"""Processed case5 Task-1 generations, one JSONL shard per scored batch.
   This is the updated code.
"""


import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional


def final_response(text: str) -> Optional[str]:
    """The DeepSeek prompt opens thinking. Ignore drafts and unfinished traces."""
    _, closed, answer = text.rpartition("</think>")
    if not closed or "<think>" in answer:
        return None
    return answer


def find_last_answer_block(text: str) -> Optional[str]:
    return answer_block_from_final(final_response(text) or "")


def answer_block_from_final(text: str) -> Optional[str]:
    """
    Returns the *last* <answer>...</answer> block found in `text`,
    or None if no block exists.

    - Case-insensitive tags: <answer> or <ANSWER>
    - Allows attributes in the opening tag: <answer id="x">
    - Dot matches newlines so multi-line blocks work
    """
    pattern = re.compile(
        r"<answer\b[^>]*>.*?</answer\s*>",
        flags=re.IGNORECASE | re.DOTALL,
    )

    matches = list(pattern.finditer(text))
    if not matches:
        return None

    return matches[-1].group(0)


def write_candidates(batch, prompts, outputs, truths, infos, metrics):
    root = os.environ.get("TASK1_LOG_DIR")
    if not root or "task1_split" not in batch:
        return
    split, phase = batch["task1_split"], batch["task1_phase"]
    step, batch_id = batch["task1_step"], batch["task1_batch_id"]
    directory = Path(root) / split / phase / f"step_{step}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{batch_id}.jsonl"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for i, (prompt, output, truth, info, scores) in enumerate(
                zip(prompts, outputs, truths, infos, metrics, strict=True)
            ):
                group, response = divmod(i, batch["task1_responses"])
                record = {
                    "task_id": 1, "task_name": "case5_puzzle_solving",
                    "split": split, "phase": phase, "job_id": os.getenv("SLURM_JOB_ID"),
                    "global_step": step, "epoch": int(os.environ["CURRENT_EPOCH"]),
                    "puzzle_id": (info or {}).get("id"), "candidate_id": f"{batch_id}-{i}",
                    "rollout_group_id": f"{batch_id}-{group}", "response_index": response + 1,
                    "task1_prompt": prompt, "raw_generation": output,
                    "answer_block": find_last_answer_block(output), "ground_truth": truth,
                    "metrics": scores,
                }
                handle.write(json.dumps(record, default=lambda value: value.tolist()) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

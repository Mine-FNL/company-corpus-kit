"""Turn an email archive into (prompt, completion) reply pairs for a style LoRA.

Only pairs inside a real thread count: message A answered by message B from a
different person becomes  prompt=A, completion=B.  The output is MLX-LM LoRA
JSONL ({"prompt": ..., "completion": ...}), split into train/valid.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence


def reply_pairs(corpus: Sequence[Dict[str, object]], min_chars: int = 80,
                max_prompt_chars: int = 4000) -> List[Dict[str, str]]:
    by_thread: Dict[str, List[Dict[str, object]]] = {}
    for doc in corpus:
        if doc.get("kind") != "email" or not doc.get("thread_id"):
            continue
        by_thread.setdefault(str(doc["thread_id"]), []).append(doc)

    pairs: List[Dict[str, str]] = []
    for thread in by_thread.values():
        thread.sort(key=lambda d: str(d.get("date") or ""))
        for a, b in zip(thread, thread[1:]):
            a_body = _body(a)
            b_body = _body(b)
            if len(b_body) < min_chars or len(a_body) < min_chars:
                continue
            a_from = str(a.get("sender") or ((a.get("participants") or [""])[0]))
            b_from = str(b.get("sender") or ((b.get("participants") or [""])[0]))
            if a_from and b_from and a_from == b_from:
                continue
            pairs.append({
                "prompt": "Write the reply to this email.\n\n" + a_body[:max_prompt_chars],
                "completion": b_body,
            })
    return pairs


def _body(doc: Dict[str, object]) -> str:
    text = str(doc.get("text") or "")
    subject = str(doc.get("subject") or "")
    if subject and text.startswith(subject):
        text = text[len(subject):]
    return text.strip()


def write_pairs(pairs: Sequence[Dict[str, str]], out_dir: Path, valid_frac: float = 0.1,
                seed: int = 7) -> Dict[str, int]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n_valid = max(1, int(len(pairs) * valid_frac)) if len(pairs) > 9 else 0
    valid, train = pairs[:n_valid], pairs[n_valid:]
    for name, rows in (("train", train), ("valid", valid)):
        with (out_dir / ("%s.jsonl" % name)).open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"train": len(train), "valid": len(valid)}


def lora_command(model: str, data_dir: str = "style-data", iters: int = 300,
                 adapter_path: str = "adapters") -> str:
    """The MLX-LM command that trains the style adapter on Apple silicon."""
    return ("mlx_lm lora --model %s --train --data %s "
            "--adapter-path %s --batch-size 1 --iters %d --save-every 100 "
            "--num-layers 8 --learning-rate 1e-5" % (model, data_dir, adapter_path, iters))

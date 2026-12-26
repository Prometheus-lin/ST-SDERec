"""Minimal logger writing to stdout and a JSONL file."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict


class ExperimentLogger:
    def __init__(self, output_dir: str, name: str = "run") -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(output_dir, f"{name}_metrics.jsonl")
        self.start = time.time()

    def log(self, payload: Dict[str, Any]) -> None:
        record = {"elapsed_sec": round(time.time() - self.start, 2)}
        record.update(payload)
        line = json.dumps(record, ensure_ascii=False)
        print(line, flush=True)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

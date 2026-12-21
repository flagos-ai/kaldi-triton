"""
archive.py — Save pipeline run artifacts to runs/<task_id>/.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

RUNS_DIR = Path(__file__).parent / "runs"


def create_run_dir(module_id: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_id = f"task_{ts}_{module_id}"
    run_dir = RUNS_DIR / task_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(run_dir: Path, filename: str, data: Any):
    path = run_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def save_text(run_dir: Path, filename: str, text: str):
    path = run_dir / filename
    path.write_text(text, encoding="utf-8")
    return path


def save_pipeline_state(run_dir: Path, state: Dict):
    save_json(run_dir, "pipeline.json", state)


def load_pipeline_state(run_dir: Path) -> Dict:
    p = run_dir / "pipeline.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}

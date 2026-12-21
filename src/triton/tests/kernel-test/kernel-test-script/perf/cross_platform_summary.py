"""Aggregate L1/L2 JSON summaries without treating absent platforms as failures."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="summary.json path; repeatable")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    rows = []
    for raw in args.input:
        payload = json.loads(Path(raw).read_text(encoding="utf-8"))
        rows.append({"platform": payload.get("platform"), "level": payload.get("level"), "status": payload.get("status"), "summary": str(Path(raw).resolve())})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema_version": "1.0", "results": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0
if __name__ == "__main__": raise SystemExit(main())

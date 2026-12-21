#!/usr/bin/env python3
"""cambricon native batched FP32 matrix-copy AOT entrypoint."""
from pathlib import Path
import subprocess,sys
if __name__ == '__main__':
 raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).resolve().parents[1]/'compile_batch_copy.py'),'--platform','cambricon',*sys.argv[1:]]))

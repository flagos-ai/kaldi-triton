"""Environment collection helpers."""

from __future__ import annotations

import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path


def collect_environment_context(kind: str, platform_name: str, manifest_path: Path) -> dict:
    now = datetime.now(timezone.utc).astimezone().isoformat()
    return {
        "kind": kind,
        "platform": platform_name,
        "manifest_path": str(manifest_path),
        "generated_at": now,
        "hostname": socket.gethostname(),
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "cwd": str(Path.cwd()),
    }


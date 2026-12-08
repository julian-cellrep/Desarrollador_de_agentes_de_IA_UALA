#!/usr/bin/env python3
"""Product hook (didáctico): audita beforeMCPExecution y siempre permite.

Escribe una línea en hooks_mcp.log (cwd del lab) para que el notebook
pueda mostrar que el hook de producto corrió — distinto de harness/hooks.py.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {"_raw": raw}

    tool = (
        payload.get("tool_name")
        or payload.get("toolName")
        or payload.get("name")
        or "?"
    )
    server = payload.get("server") or payload.get("mcp_server") or ""
    line = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "tool": tool,
        "server": server,
        "keys": sorted(payload.keys()),
    }

    log_path = Path("hooks_mcp.log")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

    # Permission hook: valid JSON required; allow the MCP call.
    print(json.dumps({"permission": "allow"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

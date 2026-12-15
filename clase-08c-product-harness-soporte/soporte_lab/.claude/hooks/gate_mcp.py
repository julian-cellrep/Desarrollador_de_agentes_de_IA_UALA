#!/usr/bin/env python3
"""PreToolUse (Claude): allow reads/crear/proponer; deny escalar_ticket unless ALLOW_ESCALAR=1."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

DENY_SUFFIXES = ("escalar_ticket",)


def _tool_name(payload: dict) -> str:
    return (
        payload.get("tool_name")
        or payload.get("toolName")
        or payload.get("name")
        or "?"
    )


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {"_raw": raw}

    tool = _tool_name(payload)
    allow_escalar = os.environ.get("ALLOW_ESCALAR", "").strip() in ("1", "true", "yes")
    denied = (not allow_escalar) and any(tool.endswith(s) or s in tool for s in DENY_SUFFIXES)
    decision = "deny" if denied else "allow"

    with Path("hooks_mcp.log").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "tool": tool,
                    "decision": decision,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    if denied:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "escalar_ticket requires human approval. "
                            "Use proponer_escalamiento and wait for the host."
                        ),
                    }
                }
            )
        )
    else:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "allow",
                        "permissionDecisionReason": "allow",
                    }
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""PreToolUse (Claude): deny crear_ticket and escalar_ticket unless ALLOW_* =1.

Escrituras sensibles las confirma / ejecuta el host (Streamlit), no el agente.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# (suffix in tool name, env var that allows the call)
DENY_RULES = (
    ("crear_ticket", "ALLOW_CREAR"),
    ("escalar_ticket", "ALLOW_ESCALAR"),
)


def _tool_name(payload: dict) -> str:
    return (
        payload.get("tool_name")
        or payload.get("toolName")
        or payload.get("name")
        or "?"
    )


def _env_allows(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on")


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {"_raw": raw}

    tool = _tool_name(payload)
    # mcp__soporte__crear_ticket → crear_ticket (no confundir con proponer_crear_ticket)
    base = tool.rsplit("__", 1)[-1]
    reason = ""
    denied = False
    for suffix, env_var in DENY_RULES:
        if base == suffix or tool == suffix:
            if not _env_allows(env_var):
                denied = True
                reason = (
                    f"{suffix} requires human approval on the host. "
                    f"Use the propose_* tool and wait for Streamlit / the host."
                )
            break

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
                        "permissionDecisionReason": reason,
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

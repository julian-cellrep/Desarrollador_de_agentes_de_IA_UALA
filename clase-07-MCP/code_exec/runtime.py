"""Runtime inyectado en el sandbox: call_mcp_tool → bridge MCP."""

from __future__ import annotations

from typing import Any, Callable

_CALLER: Callable[[str, dict[str, Any]], Any] | None = None


def set_mcp_caller(fn: Callable[[str, dict[str, Any]], Any]) -> None:
    global _CALLER
    _CALLER = fn


def call_mcp_tool(name: str, arguments: dict[str, Any]) -> Any:
    if _CALLER is None:
        raise RuntimeError("MCP caller not configured (set_mcp_caller)")
    return _CALLER(name, arguments)

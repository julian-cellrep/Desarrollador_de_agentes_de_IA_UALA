"""Genera un árbol servers/<tool>.py descubrible (notebook 10 / Anthropic pattern)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


def generate_tool_modules(
    tools: list[dict[str, Any]],
    *,
    package: str = "servers",
) -> dict[str, str]:
    """name → source of a thin wrapper that calls call_mcp_tool(name, args)."""
    files: dict[str, str] = {}
    init_exports: list[str] = []
    for t in tools:
        fn = t["function"]
        name = fn["name"]
        safe = _safe_name(name)
        desc = (fn.get("description") or name).replace('"""', "'")
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        files[f"{package}/{safe}.py"] = f'''\
"""Auto-generated MCP tool wrapper: {name}.

{desc}
"""
from __future__ import annotations

from typing import Any

from code_exec.runtime import call_mcp_tool

SCHEMA = {json.dumps(params, ensure_ascii=False)}


def {safe}(**kwargs: Any) -> Any:
    """{desc}"""
    return call_mcp_tool({name!r}, kwargs)
'''
        init_exports.append(safe)

    init_lines = [
        '"""Generated MCP tool modules — explore with listdir / import."""',
        "from __future__ import annotations",
        "",
    ]
    for safe in init_exports:
        init_lines.append(f"from .{safe} import {safe}")
    init_lines.append("")
    init_lines.append(f"__all__ = {init_exports!r}")
    init_lines.append("")
    files[f"{package}/__init__.py"] = "\n".join(init_lines)
    return files


def write_servers_tree(
    root: Path,
    tools: list[dict[str, Any]],
    *,
    package: str = "servers",
) -> Path:
    """Escribe el árbol bajo root/package y devuelve ese path."""
    root = Path(root)
    files = generate_tool_modules(tools, package=package)
    for rel, src in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")
    return root / package

"""Estimadores simples de tamaño de catálogo de tools (notebooks 08–09)."""

from __future__ import annotations

import json
from typing import Any


def tools_payload_json(tools: list[dict[str, Any]]) -> str:
    return json.dumps(tools, ensure_ascii=False, indent=2)


def tools_payload_chars(tools: list[dict[str, Any]]) -> int:
    return len(tools_payload_json(tools))


def estimate_tokens(text: str) -> int:
    """Heurística ~4 chars/token (suficiente para comparar órdenes de magnitud)."""
    return max(1, (len(text) + 3) // 4)


def summarize_tools_cost(tools: list[dict[str, Any]]) -> dict[str, Any]:
    raw = tools_payload_json(tools)
    return {
        "n_tools": len(tools),
        "chars": len(raw),
        "est_tokens": estimate_tokens(raw),
        "names": [t.get("function", {}).get("name") for t in tools],
    }


def inflate_catalog(
    base: list[dict[str, Any]],
    *,
    copies: int = 40,
    prefix: str = "dummy_tool",
) -> list[dict[str, Any]]:
    """Genera un catálogo grande clonando schemas (demo de bloat)."""
    out = list(base)
    for i in range(copies):
        for t in base:
            fn = dict(t["function"])
            fn["name"] = f"{prefix}_{i}_{fn['name']}"
            fn["description"] = (
                f"[synthetic #{i}] " + (fn.get("description") or fn["name"])
            )
            out.append({"type": "function", "function": fn})
    return out

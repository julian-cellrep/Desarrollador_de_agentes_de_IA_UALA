"""Deferred tool binding: search/bind meta-tools (notebook 09)."""

from __future__ import annotations

import json
from typing import Any, Callable

ToolRunner = Callable[[str, dict[str, Any]], dict[str, Any] | str]


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_tools",
        "description": (
            "Search the full tool catalog by keyword (name/description). "
            "Returns matching tool names and short descriptions. "
            "Call this BEFORE bind_tools when you need capabilities."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword, e.g. 'currency', 'temperature', 'weather'.",
                }
            },
            "required": ["query"],
        },
    },
}

BIND_TOOL = {
    "type": "function",
    "function": {
        "name": "bind_tools",
        "description": (
            "Bind full schemas for the given tool names into the active catalog "
            "for subsequent turns. Only bound tools (plus search/bind) are callable."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names to bind (from search_tools results).",
                }
            },
            "required": ["names"],
        },
    },
}


class DeferredToolHost:
    """Host-side progressive disclosure over a full OpenAI-style catalog."""

    def __init__(
        self,
        catalog: list[dict[str, Any]],
        run_tool: ToolRunner,
    ):
        self._by_name = {t["function"]["name"]: t for t in catalog}
        self._run = run_tool
        self._bound: dict[str, dict[str, Any]] = {}

    def search(self, query: str) -> list[dict[str, str]]:
        q = (query or "").strip().lower()
        hits: list[dict[str, str]] = []
        for name, tool in self._by_name.items():
            desc = tool["function"].get("description") or ""
            blob = f"{name} {desc}".lower()
            if q in blob or any(tok and tok in blob for tok in q.split()):
                hits.append({"name": name, "description": desc[:200]})
        return hits

    def bind(self, names: list[str]) -> dict[str, Any]:
        bound, missing = [], []
        for n in names:
            if n in self._by_name:
                self._bound[n] = self._by_name[n]
                bound.append(n)
            else:
                missing.append(n)
        return {"bound": bound, "missing": missing, "active": sorted(self._bound)}

    def tools_for_llm(self) -> list[dict[str, Any]]:
        """Meta-tools + currently bound full schemas."""
        return [SEARCH_TOOL, BIND_TOOL, *self._bound.values()]

    def run_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any] | str:
        if name == "search_tools":
            return {"matches": self.search(str(args.get("query", "")))}
        if name == "bind_tools":
            names = args.get("names") or []
            if isinstance(names, str):
                names = json.loads(names)
            return self.bind(list(names))
        if name not in self._bound:
            return {
                "error": "tool_not_bound",
                "message": (
                    f"Tool {name!r} is not bound. "
                    "Use search_tools then bind_tools first."
                ),
                "bound": sorted(self._bound),
            }
        return self._run(name, args)

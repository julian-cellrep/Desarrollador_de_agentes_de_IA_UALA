"""Lifecycle hooks para verification / governance (notebook 12).

Hooks del runtime del agente — no confundir con hooks del producto Cursor IDE.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from common.agent_graph import AgentState, ToolRunner

BeforeModel = Callable[[AgentState], AgentState]
AfterModel = Callable[[AgentState, dict[str, Any]], dict[str, Any]]
BeforeTool = Callable[[str, dict[str, Any]], dict[str, Any]]
AfterTool = Callable[[str, dict[str, Any], Any], Any]
OnError = Callable[[str, dict[str, Any], BaseException], Any]


@dataclass
class HookSet:
    before_model: BeforeModel | None = None
    after_model: AfterModel | None = None
    before_tool: BeforeTool | None = None
    after_tool: AfterTool | None = None
    on_error: OnError | None = None

    @staticmethod
    def chain_before(*fns: BeforeTool | None) -> BeforeTool | None:
        active = [f for f in fns if f is not None]
        if not active:
            return None
        if len(active) == 1:
            return active[0]

        def _before(name: str, args: dict[str, Any]) -> dict[str, Any]:
            cur = args
            for f in active:
                cur = f(name, cur)
                if isinstance(cur, dict) and cur.get("error") == "blocked":
                    return cur
            return cur

        return _before

    @staticmethod
    def chain_after(*fns: AfterTool | None) -> AfterTool | None:
        active = [f for f in fns if f is not None]
        if not active:
            return None
        if len(active) == 1:
            return active[0]

        def _after(name: str, args: dict[str, Any], result: Any) -> Any:
            cur = result
            for f in active:
                cur = f(name, args, cur)
            return cur

        return _after


def deny_tools_except(allowed: set[str]) -> BeforeTool:
    def _before(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in allowed:
            return {
                "error": "blocked",
                "message": f"Tool {name!r} denied by hook allowlist",
                "allowed": sorted(allowed),
            }
        return args

    return _before


def one_tool_call_per_turn(
    state: AgentState,
    assistant: dict[str, Any],
) -> dict[str, Any]:
    """after_model: el host deja como máximo una tool_call por turno de Model.

    Evita que el modelo planee una cadena inventando montos en paralelo
    (USD→EUR y EUR→GBP en el mismo mensaje). Las siguientes vueltas del
    loop usan el `converted` real del role=tool anterior.
    """
    del state  # API estable de HookSet.after_model; no hace falta el state acá
    tcs = assistant.get("tool_calls") or []
    if len(tcs) <= 1:
        return assistant
    kept = tcs[:1]
    dropped = [t.get("function", {}).get("name") for t in tcs[1:]]
    kept_name = kept[0].get("function", {}).get("name")
    print(
        f"harness: one_tool_call_per_turn — keep {kept_name!r}, drop {dropped}",
        flush=True,
    )
    out = dict(assistant)
    out["tool_calls"] = kept
    return out


def assert_result_has_keys(tool_name: str, keys: set[str]) -> AfterTool:
    def _after(name: str, args: dict[str, Any], result: Any) -> Any:
        if name != tool_name:
            return result
        if isinstance(result, dict) and result.get("error"):
            return result
        if not isinstance(result, dict):
            return {
                "error": "assert_failed",
                "message": f"Expected dict from {tool_name}, got {type(result).__name__}",
            }
        missing = sorted(keys - set(result))
        if missing:
            return {
                "error": "assert_failed",
                "message": f"{tool_name} missing keys: {missing}",
                "got_keys": sorted(result),
            }
        return result

    return _after


def make_retry_on_error(
    run_tool: ToolRunner,
    *,
    max_retries: int = 3,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> ToolRunner:
    """Envuelve un runner con reintentos (governance en la capa de acción)."""

    def _run(name: str, args: dict[str, Any]) -> Any:
        last: BaseException | None = None
        for attempt in range(1, max_retries + 1):
            try:
                return run_tool(name, args)
            except retry_exceptions as e:  # noqa: BLE001
                last = e
                print(f"  retry {attempt}/{max_retries} after {type(e).__name__}: {e}", flush=True)
                if attempt == max_retries:
                    break
        assert last is not None
        return {"error": type(last).__name__, "message": str(last), "retries": max_retries}

    return _run


@dataclass
class RunBudget:
    """Gobernanza simple: tope de tool calls (y opcional wall time)."""

    max_tool_calls: int = 10
    max_wall_s: float | None = None
    tool_calls: int = 0
    _t0: float = field(default_factory=time.perf_counter)

    def before_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.tool_calls >= self.max_tool_calls:
            return {
                "error": "blocked",
                "message": f"RunBudget: max_tool_calls={self.max_tool_calls} reached",
                "tool_calls": self.tool_calls,
            }
        if self.max_wall_s is not None and (time.perf_counter() - self._t0) > self.max_wall_s:
            return {
                "error": "blocked",
                "message": f"RunBudget: max_wall_s={self.max_wall_s} exceeded",
            }
        return args

    def after_tool(self, name: str, args: dict[str, Any], result: Any) -> Any:
        # Solo cuenta ejecuciones que no fueron blocked en before_tool
        if isinstance(result, dict) and result.get("error") == "blocked":
            return result
        self.tool_calls += 1
        return result

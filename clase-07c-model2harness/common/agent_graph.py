"""StateGraph mínimo: agent ↔ tools con max_steps (+ hooks opcionales, notebook 12)."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, TYPE_CHECKING, TypedDict

from langgraph.graph import END, START, StateGraph

if TYPE_CHECKING:
    from harness.hooks import HookSet

ChatFn = Callable[..., dict[str, Any]]
ToolRunner = Callable[[str, dict[str, Any]], dict[str, Any] | str]
ToolsSpec = list[dict] | Callable[[], list[dict]]


class AgentState(TypedDict):
    messages: list[dict]
    step: int
    max_steps: int


def build_tool_agent_graph(
    chat_fn: ChatFn,
    tools: ToolsSpec,
    run_tool: ToolRunner,
    *,
    show_prompts: bool = False,
    hooks: HookSet | None = None,
):
    """Arma un grafo agent → (tools → agent)* → END.

    chat_fn(messages, tools=..., show_prompt=...) → assistant message dict
    run_tool(name, args) → result dict o string (se serializa a JSON en role=tool)
    tools: lista fija o callable que devuelve el catálogo actual (notebook 09).
    hooks: lifecycle opcional (notebook 12); None = comportamiento previo.
    """

    def _current_tools() -> list[dict]:
        return tools() if callable(tools) else tools

    def agent_node(state: AgentState) -> dict[str, Any]:
        if hooks and hooks.before_model is not None:
            state = hooks.before_model(state)

        step = state["step"] + 1
        print(f"\n######## agent step {step}/{state['max_steps']} ########", flush=True)
        t0 = time.perf_counter()
        assistant = chat_fn(
            state["messages"],
            tools=_current_tools(),
            show_prompt=show_prompts,
        )
        if hooks and hooks.after_model is not None:
            assistant = hooks.after_model(state, assistant)
        dt = time.perf_counter() - t0
        print(f"llm done in {dt:.1f}s", flush=True)
        print("assistant:", json.dumps(assistant, ensure_ascii=False)[:500], flush=True)
        return {
            "messages": state["messages"] + [assistant],
            "step": step,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        new_msgs: list[dict] = []
        print("→ tools_node", flush=True)
        for i, tc in enumerate(last.get("tool_calls") or []):
            fn = tc["function"]
            name, args = fn["name"], fn["arguments"]
            if isinstance(args, str):
                args = json.loads(args)

            if hooks and hooks.before_tool is not None:
                args = hooks.before_tool(name, args)
                if isinstance(args, dict) and args.get("error") == "blocked":
                    result: Any = args
                    print(f"tool ✗ blocked {name}: {args.get('message')}", flush=True)
                    content = json.dumps(result, ensure_ascii=False)
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "name": name,
                        "content": content,
                    }
                    tool_msg["tool_call_id"] = tc.get("id") or f"call_{i}"
                    new_msgs.append(tool_msg)
                    continue

            print(f"tool → {name}({args})", flush=True)
            t0 = time.perf_counter()
            try:
                result = run_tool(name, args)
            except Exception as e:  # noqa: BLE001
                if hooks and hooks.on_error is not None:
                    try:
                        result = hooks.on_error(name, args, e)
                    except Exception as e2:  # noqa: BLE001
                        result = {"error": type(e2).__name__, "message": str(e2)}
                else:
                    result = {"error": type(e).__name__, "message": str(e)}

            if hooks and hooks.after_tool is not None:
                result = hooks.after_tool(name, args, result)

            print(f"  tool done in {time.perf_counter() - t0:.1f}s", flush=True)
            content = (
                result
                if isinstance(result, str)
                else json.dumps(result, ensure_ascii=False)
            )
            tool_msg = {
                "role": "tool",
                "name": name,
                "content": content,
            }
            if tc.get("id"):
                tool_msg["tool_call_id"] = tc["id"]
            else:
                tool_msg["tool_call_id"] = f"call_{i}"
            new_msgs.append(tool_msg)
            print("  →", content[:300], flush=True)
        return {"messages": state["messages"] + new_msgs}

    def route(state: AgentState) -> str:
        if state["step"] >= state["max_steps"]:
            print(f"\n(max_steps={state['max_steps']} alcanzado → END)")
            return "end"
        last = state["messages"][-1]
        if last.get("role") == "assistant" and last.get("tool_calls"):
            return "tools"
        print("\n(sin tool_calls → END)")
        return "end"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", "end": END},
    )
    g.add_edge("tools", "agent")
    return g.compile()


def default_tool_runner(tool_impl: dict[str, Callable[..., Any]]) -> ToolRunner:
    def _run(name: str, args: dict[str, Any]) -> Any:
        if name not in tool_impl:
            raise KeyError(f"Unknown tool: {name}")
        return tool_impl[name](**args)

    return _run

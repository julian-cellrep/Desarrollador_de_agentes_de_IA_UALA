"""Cliente MCP stdio + helpers para el grafo de agentes (notebook 04).

Descubre tools con `tools/list`, las traduce al schema OpenAI-style, y ejecuta
`tools/call` — la ejecución ocurre en el proceso del servidor MCP, no en el agente.

La sesión vive en un thread con su propio event loop (anyio exige entrar/salir
del cancel scope en la misma task).
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # clase-07c-model2harness (para importar `common` en el subproceso)
DEFAULT_SERVER = HERE / "server_stdio.py"


def mcp_tools_to_openai(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convierte tools de `list_tools()` al formato OpenAI-style / Qwen / Bedrock adapter."""
    out: list[dict[str, Any]] = []
    for t in mcp_tools:
        params = getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or t.name,
                    "parameters": params,
                },
            }
        )
    return out


def _parse_call_result(result: Any) -> dict[str, Any] | str:
    """Extrae JSON/texto del CallToolResult de MCP."""
    if getattr(result, "isError", False):
        texts = []
        for block in result.content or []:
            texts.append(getattr(block, "text", str(block)))
        return {"error": "mcp_tool_error", "message": "\n".join(texts)}

    structured = getattr(result, "structuredContent", None) or getattr(
        result, "structured_content", None
    )
    if isinstance(structured, dict):
        return structured

    texts: list[str] = []
    for block in result.content or []:
        if getattr(block, "type", None) == "text" or hasattr(block, "text"):
            texts.append(block.text)
    if not texts:
        return {"result": str(result)}
    raw = "\n".join(texts)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


class MCPToolBridge:
    """Sesión stdio en background thread; list/call síncronos para LangGraph."""

    def __init__(
        self,
        server_script: str | Path = DEFAULT_SERVER,
        python_executable: str | None = None,
        cwd: str | Path | None = None,
    ):
        self.server_script = Path(server_script).resolve()
        self.python_executable = python_executable or sys.executable
        self.cwd = Path(cwd).resolve() if cwd else ROOT
        self._loop = asyncio.new_event_loop()
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._openai_tools: list[dict[str, Any]] = []
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._stop = asyncio.Event()

    def start(self) -> list[dict[str, Any]]:
        if self._thread and self._thread.is_alive():
            return self.list_openai_tools()

        self._stop = asyncio.Event()
        self._ready.clear()
        self._error = None

        def _run() -> None:
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(self._session_lifetime())
            except BaseException as e:  # noqa: BLE001
                self._error = e
                self._ready.set()

        self._thread = threading.Thread(target=_run, name="mcp-stdio", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise TimeoutError("MCP server no inicializó a tiempo (60s)")
        if self._error is not None:
            raise RuntimeError(f"MCP bridge failed: {self._error}") from self._error
        return self.list_openai_tools()

    async def _session_lifetime(self) -> None:
        import os

        # Prefer PYTHONPATH via env so `common` resolves in the child process.
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(self.cwd) if not existing else f"{self.cwd}{os.pathsep}{existing}"
        )
        params = StdioServerParameters(
            command=self.python_executable,
            args=[str(self.server_script)],
            cwd=str(self.cwd),
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                self._openai_tools = mcp_tools_to_openai(list(listed.tools))
                self._session = session
                self._ready.set()
                await self._stop.wait()
                self._session = None

    def list_openai_tools(self) -> list[dict[str, Any]]:
        return list(self._openai_tools)

    def _submit(self, coro: Any) -> Any:
        if self._loop.is_closed():
            raise RuntimeError("event loop cerrado")
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=120)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | str:
        if self._session is None:
            raise RuntimeError("MCPToolBridge no inicializado; llamá start() primero")

        async def _call() -> dict[str, Any] | str:
            assert self._session is not None
            result = await self._session.call_tool(name, arguments=arguments)
            return _parse_call_result(result)

        return self._submit(_call())

    def close(self) -> None:
        if self._loop.is_closed():
            return

        def _signal_stop() -> None:
            self._stop.set()

        self._loop.call_soon_threadsafe(_signal_stop)
        if self._thread is not None:
            self._thread.join(timeout=30)
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
            try:
                self._loop.run_until_complete(asyncio.sleep(0))
            except Exception:
                pass
            self._loop.close()
        self._session = None

    def __enter__(self) -> MCPToolBridge:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


async def demo_list_and_call() -> None:
    """Smoke test rápido: list + una conversión (sesión corta)."""
    import os

    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) if not existing else f"{ROOT}{os.pathsep}{existing}"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(DEFAULT_SERVER)],
        cwd=str(ROOT),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("MCP tools:", [t.name for t in tools.tools])
            result = await session.call_tool(
                "convert_currency",
                arguments={"amount": 10, "from_currency": "USD", "to_currency": "EUR"},
            )
            print("call result:", _parse_call_result(result))


if __name__ == "__main__":
    asyncio.run(demo_list_and_call())
    print("--- bridge ---")
    with MCPToolBridge() as bridge:
        print([t["function"]["name"] for t in bridge.list_openai_tools()])
        print(
            bridge.call(
                "convert_currency",
                {"amount": 5, "from_currency": "USD", "to_currency": "EUR"},
            )
        )
    print("bridge closed ok")

"""Cliente MCP HTTP/SSE (notebook 05): conecta a un server ya levantado.

No spawnea el servidor (a diferencia de client_stdio). Opcionalmente filtra
el catálogo de tools visibles (mismo espíritu que el allowlist del notebook 03,
pero en el host/cliente).
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from typing import Any, Iterable

from mcp import ClientSession
from mcp.client.sse import sse_client

from mcp_host.client_stdio import _parse_call_result, mcp_tools_to_openai

DEFAULT_SSE_URL = "http://127.0.0.1:8765/sse"


class MCPHttpBridge:
    """Sesión SSE en background thread; list/call síncronos para LangGraph."""

    def __init__(
        self,
        sse_url: str = DEFAULT_SSE_URL,
        allowed_tools: Iterable[str] | None = None,
    ):
        self.sse_url = sse_url
        self._allowed = set(allowed_tools) if allowed_tools is not None else None
        self._loop = asyncio.new_event_loop()
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._openai_tools: list[dict[str, Any]] = []
        self._all_openai_tools: list[dict[str, Any]] = []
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

        self._thread = threading.Thread(target=_run, name="mcp-http", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise TimeoutError(
                f"Cliente HTTP no conectó a {self.sse_url} a tiempo (60s). "
                "¿Está corriendo `python -m mcp_host.server_http`?"
            )
        if self._error is not None:
            raise RuntimeError(f"MCP HTTP bridge failed: {self._error}") from self._error
        return self.list_openai_tools()

    def _apply_filter(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._allowed is None:
            return list(tools)
        return [t for t in tools if t["function"]["name"] in self._allowed]

    async def _session_lifetime(self) -> None:
        async with sse_client(self.sse_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                self._all_openai_tools = mcp_tools_to_openai(list(listed.tools))
                self._openai_tools = self._apply_filter(self._all_openai_tools)
                self._session = session
                self._ready.set()
                await self._stop.wait()
                self._session = None

    def set_allowed_tools(self, names: Iterable[str] | None) -> list[dict[str, Any]]:
        """Filtra el catálogo visible (None = todas). No reconsulta el server."""
        self._allowed = set(names) if names is not None else None
        self._openai_tools = self._apply_filter(self._all_openai_tools)
        return self.list_openai_tools()

    def list_openai_tools(self) -> list[dict[str, Any]]:
        return list(self._openai_tools)

    def list_all_server_tools(self) -> list[str]:
        return [t["function"]["name"] for t in self._all_openai_tools]

    def _submit(self, coro: Any) -> Any:
        if self._loop.is_closed():
            raise RuntimeError("event loop cerrado")
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=120)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | str:
        if self._session is None:
            raise RuntimeError("MCPHttpBridge no inicializado; llamá start() primero")
        if self._allowed is not None and name not in self._allowed:
            return {
                "error": "tool_not_allowed",
                "message": f"Tool {name!r} is not in the client catalog filter",
                "allowed": sorted(self._allowed),
            }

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

    def __enter__(self) -> MCPHttpBridge:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

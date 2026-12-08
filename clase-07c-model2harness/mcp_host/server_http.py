"""Servidor MCP de larga vida (SSE sobre HTTP) — notebook 05.

A diferencia del stdio, este proceso ya está levantado; el cliente HTTP
solo se conecta a la URL. No lo spawnea el agente.

  cd clase-07c-model2harness
  python -m mcp_host.server_http
  # SSE endpoint: http://127.0.0.1:8765/sse
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_host.app import build_mcp  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP tools server (SSE/HTTP)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    mcp = build_mcp(host=args.host, port=args.port)
    # stderr ok: stdout no se usa para JSON-RPC en SSE
    print(
        f"MCP SSE listening on http://{args.host}:{args.port}/sse",
        file=sys.stderr,
        flush=True,
    )
    mcp.run(transport="sse")


if __name__ == "__main__":
    main()

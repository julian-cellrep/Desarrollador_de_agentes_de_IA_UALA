"""Servidor MCP (stdio) que expone las tools de clima y divisas.

El cliente (`mcp_host.client_stdio` / notebook 04) lanza este proceso por stdio.
No uses print() de debug en stdout: ahí viaja el JSON-RPC del protocolo.

Correr desde `clase-07c-model2harness/` (para que `common` esté en el path):
  python -m mcp_host.server_stdio
"""

from __future__ import annotations

import sys
from pathlib import Path

# Permite `python mcp_host/server_stdio.py` sin -m
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_host.app import build_mcp  # noqa: E402

if __name__ == "__main__":
    build_mcp().run(transport="stdio")

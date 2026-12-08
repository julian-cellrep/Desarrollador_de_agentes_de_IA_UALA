"""Agrega `clase-07c-model2harness` a sys.path para notebooks (common / mcp_host)."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_clase07_path() -> Path:
    """Inserta la raíz de la clase en sys.path y la devuelve."""
    here = Path.cwd().resolve()
    candidates = [here, here / "clase-07c-model2harness", *here.parents]
    root = None
    for c in candidates:
        if (c / "common").is_dir() and (c / "mcp_host").is_dir():
            root = c
            break
    if root is None:
        raise FileNotFoundError(
            "No encontré common/ + mcp_host/. Corré el notebook desde "
            "clase-07c-model2harness/ o desde la raíz del repo."
        )
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root

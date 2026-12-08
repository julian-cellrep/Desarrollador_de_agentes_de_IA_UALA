"""Sandbox mínimo: exec en proceso hijo con timeout y cwd jail (notebook 10)."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any


def run_user_code(
    code: str,
    *,
    cwd: Path,
    python_executable: str | None = None,
    timeout_s: float = 30.0,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Ejecuta `code` en un subprocess con cwd=jail.

    El código puede `import servers` y `from code_exec.runtime import call_mcp_tool`
    si PYTHONPATH incluye la raíz de clase-07c-model2harness. Para demos locales sin MCP en el
    hijo, preferí inyectar resultados vía un script wrapper — ver notebook 10.
    """
    cwd = Path(cwd).resolve()
    cwd.mkdir(parents=True, exist_ok=True)
    script = cwd / "_user_script.py"
    script.write_text(textwrap.dedent(code).strip() + "\n", encoding="utf-8")

    env = dict(**{**(extra_env or {})})
    # Inherit PATH-like essentials via subprocess default env then overlay
    import os

    full_env = os.environ.copy()
    full_env.update(env)
    # Ensure clase-07 root + cwd on PYTHONPATH
    root = cwd if (cwd / "code_exec").is_dir() else cwd.parent
    pp = full_env.get("PYTHONPATH", "")
    full_env["PYTHONPATH"] = (
        f"{root}{os.pathsep}{cwd}" if not pp else f"{root}{os.pathsep}{cwd}{os.pathsep}{pp}"
    )

    py = python_executable or sys.executable
    try:
        proc = subprocess.run(
            [py, str(script)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=full_env,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": "timeout",
            "message": f"Exceeded {timeout_s}s",
            "stdout": "",
            "stderr": "",
        }

    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def run_with_inprocess_mcp(
    code: str,
    *,
    mcp_call: Any,
    servers_parent: Path,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Ejecuta código en-process (mismo intérprete) con call_mcp_tool cableado.

    Más simple para la clase que un subprocess con bridge MCP serializado.
    Sigue aislando el namespace del usuario; no es un sandbox de seguridad real.
    """
    from code_exec.runtime import set_mcp_caller

    set_mcp_caller(mcp_call)
    ns: dict[str, Any] = {"__name__": "__user__"}
    # Permitir import servers desde servers_parent
    import sys

    parent = str(Path(servers_parent).resolve())
    if parent not in sys.path:
        sys.path.insert(0, parent)

    import io
    from contextlib import redirect_stdout, redirect_stderr

    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            exec(compile(textwrap.dedent(code).strip() + "\n", "<user>", "exec"), ns, ns)
        return {
            "ok": True,
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
            "locals_keys": sorted(k for k in ns if not k.startswith("_")),
        }
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False,
            "error": type(e).__name__,
            "message": str(e),
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
        }

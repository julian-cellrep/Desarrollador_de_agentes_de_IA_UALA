# cursor_sdk_lab — Cursor SDK desde Python (notebook 07)

Mini-workspace para llamar al **mismo tipo de harness** que Cursor (skills, hooks, MCP), pero desde el notebook con el paquete `cursor-sdk`.

## Requisitos

1. Env conda `clase-07-mcp` actualizado:

```bash
cd clase-07c-model2harness
conda activate clase-07-mcp
conda env update -f environment.yml --prune
# o solo: pip install cursor-sdk
```

2. API key de Cursor (Dashboard → [Integrations](https://cursor.com/dashboard/integrations)):

```bash
export CURSOR_API_KEY=cursor_...
```

También podés ponerla en el `.env` de la raíz del repo (el notebook carga `python-dotenv` si está disponible).

## Qué hay acá

| Path | Rol |
|------|-----|
| `AGENTS.md` | Instrucciones de proyecto |
| `.cursor/skills/fx-helper/SKILL.md` | Skill de procedimiento FX |
| `.cursor/hooks.json` + `hooks/log_before_mcp.py` | Hook de **producto** (`beforeMCPExecution`) |

El notebook 07 pasa `LocalAgentOptions(cwd=este_dir, setting_sources=["project"])` e **inline MCP** al `mcp_host.server_stdio` de la clase.

## Nota

Correr el agente **consume usage** de tu cuenta Cursor. El hook solo audita (siempre `allow`); no es un sandbox de seguridad.

# claude_sdk_lab — Claude Agent SDK desde Python (notebook 07)

Mini-workspace para llamar al **mismo tipo de harness** que Claude Code (skills, hooks, MCP), pero desde el notebook con el paquete `claude-agent-sdk`.

Paralelo de [`cursor_sdk_lab/`](../cursor_sdk_lab/).

## Requisitos

1. Env conda `clase-07-mcp` actualizado:

```bash
cd clase-07c-model2harness
conda activate clase-07-mcp
conda env update -f environment.yml --prune
# o solo: pip install claude-agent-sdk
```

2. API key de Anthropic:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

También podés ponerla en el `.env` de la raíz del repo (el notebook carga `python-dotenv` si está disponible).

## Qué hay acá

| Path | Rol |
|------|-----|
| `CLAUDE.md` | Instrucciones de proyecto (equiv. `AGENTS.md` en Cursor) |
| `.claude/skills/fx-helper/SKILL.md` | Skill de procedimiento FX |

El notebook 07 pasa `ClaudeAgentOptions(cwd=este_dir, setting_sources=["project"], skills=["fx-helper"])`, **inline MCP** al `mcp_host.server_stdio` de la clase, y un hook **programático** `PreToolUse` que audita llamadas MCP (escribe `hooks_mcp.log`).

## Diferencia vs Cursor SDK (didáctica)

| | Cursor SDK | Claude Agent SDK |
|--|------------|------------------|
| Paquete | `cursor-sdk` | `claude-agent-sdk` |
| Auth | `CURSOR_API_KEY` | `ANTHROPIC_API_KEY` |
| Instrucciones | `AGENTS.md` | `CLAUDE.md` |
| Skills path | `.cursor/skills/` | `.claude/skills/` |
| Hooks en este lab | `.cursor/hooks.json` (archivo) | callback `PreToolUse` en Python |
| API notebook | sync (`Agent.prompt`) | async (`query` + `await`) |

## Nota

Correr el agente **consume usage** de tu cuenta Anthropic. El hook solo audita (`permissionDecision: allow`); no es un sandbox de seguridad.

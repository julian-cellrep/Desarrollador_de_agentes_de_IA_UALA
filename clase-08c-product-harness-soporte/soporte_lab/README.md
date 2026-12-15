# soporte_lab — cwd del agente (clase 08c)

Mini-workspace para Claude Agent SDK / chat Streamlit.

| Path | Rol |
|------|-----|
| `CLAUDE.md` | Instrucciones de proyecto |
| `.claude/skills/soporte-tickets/` | Skill de routing |
| `.claude/settings.json` + `hooks/gate_mcp.py` | Deniega `escalar_ticket` salvo `ALLOW_ESCALAR=1` |

El server MCP no vive acá: lo lanza el notebook / chat apuntando a `../mcp_soporte/servidor_soporte_mcp.py`.

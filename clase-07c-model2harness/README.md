# Clase 7 — Del modelo al harness (escalera)

Scaffolding de agentes robustos: del modelo crudo al harness (MCP es un capítulo de Action, no el título de la clase).

## Slides

Deck Marp (Markdown): [`slides/clase-07-del-modelo-al-harness.md`](slides/clase-07-del-modelo-al-harness.md) — *Clase 7 — Del modelo al harness: scaffolding de agentes robustos*.

Abrí el `.md` con la extensión Marp en VS Code/Cursor, o exportá a PDF/HTML desde ahí.

## Secuencia de notebooks

1. `01-tool-calling-review.ipynb` — tool calling **bajo el capó** con `Qwen/Qwen2.5-7B-Instruct` + `apply_chat_template` (máxima visibilidad del prompt).
2. `02-langgraph-tool-loop.ipynb` — el mismo loop orquestado con **LangGraph** (`StateGraph` a mano, `max_steps`). Backend `openai`, `aws` (Bedrock/Claude) o `local` (Qwen).
3. `03-tool-registry-contracts.ipynb` — **registry** con contratos Pydantic, allowlist, timeouts y errores estructurados; mismo grafo, mejor ingeniería de tools.
4. `04-mcp-client-server.ipynb` — **MCP stdio**: el cliente **lanza** un servidor; `tools/list` / `tools/call` alimentan el grafo.
5. `05-mcp-http-sse.ipynb` — **MCP remoto HTTP/SSE**: server **ya levantado**; el cliente **conecta** a una URL, puede filtrar el catálogo.
6. `06-host-vs-protocol.ipynb` — **Host / harness** vs protocolo MCP (quién decide la política).
7. `07-product-harnesses.ipynb` — **Cursor** / **Claude Code** + SDKs desde Python (`cursor_sdk_lab/`, `claude_sdk_lab/`).
8. `08-context-economics.ipynb` — Economía de contexto: skills + catálogos MCP; medir bloat vs filtro.
9. `09-deferred-tool-binding.ipynb` — Progressive disclosure runnable: `search_tools` → `bind_tools` en LangGraph.
10. `10-code-execution-mcp.ipynb` — Code execution with MCP (patrón Anthropic): tools como FS/código + sandbox didáctico.
11. `11-harness-blueprint.ipynb` — Blueprint del harness: 6 componentes, 4 paradigmas, checklist de completitud + evidencia de surveys.
12. `12-verification-hooks.ipynb` — Verification & governance: lifecycle hooks (deny, assert, retry, budget) en el loop.
13. `13-sandbox-concepts.ipynb` — Sandbox: escalera de aislamiento y límites de “solo Docker” (conceptual; Docker no es must).
14. `14-harness-capstone.ipynb` — **Capstone:** ensamblá tu mini-harness en LangGraph (rúbrica must/stretch; base para la próxima clase).

## Layout de código

```text
clase-07c-model2harness/
  01-…14-*.ipynb
  path_setup.py          # sys.path helper para notebooks
  common/                # tools, registry, LLMs, LangGraph (+ hooks opcionales)
  mcp_host/              # servers/clients MCP (no confundir con PyPI `mcp`)
  harness/               # context metrics, deferred, hooks, capstone rubric (08–14)
  code_exec/             # FS de tools + sandbox (10)
  cursor_sdk_lab/        # cwd para Cursor SDK (AGENTS.md, skill, hooks) — notebook 07
  claude_sdk_lab/        # cwd para Claude Agent SDK (CLAUDE.md, skill) — notebook 07
```

| Carpeta / archivo | Rol |
|---|---|
| `common/` | Tools HTTP (Open-Meteo + Frankfurter), registry, LLMs, LangGraph |
| `mcp_host/server_stdio.py` | Servidor MCP FastMCP (stdio); lo spawnea el cliente |
| `mcp_host/client_stdio.py` | Cliente + `MCPToolBridge` para LangGraph |
| `mcp_host/server_http.py` | Servidor MCP SSE (ya up; el cliente se conecta) |
| `mcp_host/client_http.py` | `MCPHttpBridge`: connect + filtro + bridge síncrono |
| `harness/` | `context_metrics`, `DeferredToolHost`, `hooks`, `capstone_rubric` |
| `code_exec/` | Generación `servers/*.py` + `run_with_inprocess_mcp` |
| `cursor_sdk_lab/` | Mini-workspace Cursor SDK: skills + hooks + `AGENTS.md` |
| `claude_sdk_lab/` | Mini-workspace Claude Agent SDK: skill + `CLAUDE.md` |

## Entorno

```bash
conda env create -f clase-07c-model2harness/environment.yml
conda activate clase-07-mcp
# si el env ya existía:
conda env update -f clase-07c-model2harness/environment.yml --prune
# (incluye mcp, cursor-sdk y claude-agent-sdk para el notebook 07)
```

Para las secciones SDK del notebook 07 necesitás además:

```bash
export CURSOR_API_KEY=cursor_...      # https://cursor.com/dashboard/integrations
export ANTHROPIC_API_KEY=sk-ant-...   # Claude Agent SDK
```

O con pip:

```bash
pip install -r clase-07c-model2harness/requirements.txt
```

Para notebooks 02–05, 09, 12 y 14, elegí un backend LLM y configurá el `.env` de la raíz (ver `.env.example`):

```bash
# BACKEND = "openai"
OPENAI_API_KEY=...
# OPENAI_MODEL=gpt-4o-mini   # o OPENAI_MODEL_ID

# BACKEND = "aws"  (alias: "bedrock")
AWS_REGION=us-east-1
# AWS_ACCESS_KEY_ID=... / AWS_SECRET_ACCESS_KEY=...  o AWS_BEARER_TOKEN_BEDROCK=...
BEDROCK_MODEL_ID_CLAUDE=global.anthropic.claude-sonnet-4-6
```

Smoke test stdio (sin notebook):

```bash
cd clase-07c-model2harness
python -m mcp_host.client_stdio
```

Server HTTP para el notebook 05 / lab Cursor (dejar corriendo en una terminal):

```bash
cd clase-07c-model2harness
python -m mcp_host.server_http
# SSE: http://127.0.0.1:8765/sse
```

## Hardware (solo backend local / notebook 01)

`Qwen2.5-7B-Instruct` necesita ~14–16 GB VRAM o Apple Silicon con memoria unificada generosa (≥16 GB). La primera corrida descarga ~15 GB del modelo. Los backends **openai** / **aws** no requieren GPU.

## Cómo correr

Abrí los notebooks desde `clase-07c-model2harness/` (o desde la raíz del repo: `path_setup` resuelve ambos casos):

```bash
jupyter notebook clase-07c-model2harness/01-tool-calling-review.ipynb
# ...
jupyter notebook clase-07c-model2harness/12-verification-hooks.ipynb
jupyter notebook clase-07c-model2harness/13-sandbox-concepts.ipynb
jupyter notebook clase-07c-model2harness/14-harness-capstone.ipynb
```



# Clase 7 — De tool calling a MCP (escalera)

## Secuencia de notebooks

1. `01-tool-calling-review.ipynb` — tool calling **bajo el capó** con `Qwen/Qwen2.5-7B-Instruct` + `apply_chat_template` (máxima visibilidad del prompt).
2. `02-langgraph-tool-loop.ipynb` — el mismo loop orquestado con **LangGraph** (`StateGraph` a mano, `max_steps`). Backend `openai`, `aws` (Bedrock/Claude) o `local` (Qwen).
3. `03-tool-registry-contracts.ipynb` — **registry** con contratos Pydantic, allowlist, timeouts y errores estructurados; mismo grafo, mejor ingeniería de tools.
4. `04-mcp-client-server.ipynb` — **MCP stdio**: el cliente **lanza** un servidor; `tools/list` / `tools/call` alimentan el grafo.
5. `05-mcp-http-sse.ipynb` — **MCP remoto HTTP/SSE** (avanzado/producción): server **ya levantado**; el cliente **conecta** a una URL, puede filtrar el catálogo, y alimenta el mismo grafo.

## Layout de código

```text
clase-07-MCP/
  01-…05-*.ipynb
  path_setup.py          # sys.path helper para notebooks
  common/                # compartido por todos los notebooks
    tools.py
    registry.py
    agent_graph.py
    llm_local.py
    llm_cloud.py
  mcp_host/              # frontera MCP (no confundir con el paquete PyPI `mcp`)
    app.py               # FastMCP + tools compartidas
    server_stdio.py      # transport stdio (notebook 04)
    client_stdio.py      # bridge stdio → LangGraph
    server_http.py       # transport SSE/HTTP de larga vida (notebook 05)
    client_http.py       # bridge HTTP/SSE → LangGraph (notebook 05)
```

| Carpeta / archivo | Rol |
|---|---|
| `common/` | Tools HTTP (Open-Meteo + Frankfurter), registry, LLMs, LangGraph |
| `mcp_host/server_stdio.py` | Servidor MCP FastMCP (stdio); lo spawnea el cliente |
| `mcp_host/client_stdio.py` | Cliente + `MCPToolBridge` para LangGraph |
| `mcp_host/server_http.py` | Servidor MCP SSE (ya up; el cliente se conecta) |
| `mcp_host/client_http.py` | `MCPHttpBridge`: connect + filtro + bridge síncrono |

## Entorno

```bash
conda env create -f clase-07-MCP/environment.yml
conda activate clase-07-mcp
# si el env ya existía:
# pip install 'mcp>=1.2,<2'
```

O con pip:

```bash
pip install -r clase-07-MCP/requirements.txt
```

Para notebooks 02–05, elegí un backend LLM y configurá el `.env` de la raíz (ver `.env.example`):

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
cd clase-07-MCP
python -m mcp_host.client_stdio
```

Server HTTP para el notebook 05 (dejar corriendo en una terminal):

```bash
cd clase-07-MCP
python -m mcp_host.server_http
# SSE: http://127.0.0.1:8765/sse
```

## Hardware (solo backend local / notebook 01)

`Qwen2.5-7B-Instruct` necesita ~14–16 GB VRAM o Apple Silicon con memoria unificada generosa (≥16 GB). La primera corrida descarga ~15 GB del modelo. Los backends **openai** / **aws** no requieren GPU.

## Cómo correr

Abrí los notebooks desde `clase-07-MCP/` (o desde la raíz del repo: `path_setup` resuelve ambos casos):

```bash
jupyter notebook clase-07-MCP/01-tool-calling-review.ipynb
jupyter notebook clase-07-MCP/02-langgraph-tool-loop.ipynb
jupyter notebook clase-07-MCP/03-tool-registry-contracts.ipynb
jupyter notebook clase-07-MCP/04-mcp-client-server.ipynb
jupyter notebook clase-07-MCP/05-mcp-http-sse.ipynb
```

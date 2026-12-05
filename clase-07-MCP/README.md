# Clase 7 — De tool calling a MCP (escalera)

## Secuencia de notebooks

1. `01-tool-calling-review.ipynb` — tool calling **bajo el capó** con `Qwen/Qwen2.5-7B-Instruct` + `apply_chat_template` (máxima visibilidad del prompt).
2. `02-langgraph-tool-loop.ipynb` — el mismo loop orquestado con **LangGraph** (`StateGraph` a mano, `max_steps`). Backend `openai`, `aws` (Bedrock/Claude) o `local` (Qwen).
3. `03-tool-registry-contracts.ipynb` — **registry** con contratos Pydantic, allowlist, timeouts y errores estructurados; mismo grafo, mejor ingeniería de tools.
4. `04-mcp-client-server.ipynb` — **MCP**: las mismas tools en un servidor stdio; el cliente hace `tools/list` / `tools/call` y alimenta el grafo.

## Módulos de soporte

| Archivo | Rol |
|---|---|
| `tools.py` | Implementaciones HTTP (Open-Meteo + Frankfurter) |
| `llm_local.py` | Carga Qwen + parseo `<tool_call>` |
| `llm_cloud.py` | `load_llm(backend)`: OpenAI + Bedrock/Claude + factory `local` |
| `agent_graph.py` | `StateGraph` agent ↔ tools |
| `registry.py` | `ToolSpec` / `ToolRegistry` (notebook 03) |
| `mcp_server.py` | Servidor MCP FastMCP (stdio) |
| `mcp_client.py` | Cliente + `MCPToolBridge` para LangGraph |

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

Para notebooks 02–04, elegí un backend LLM y configurá el `.env` de la raíz (ver `.env.example`):

```bash
# BACKEND = "openai"
OPENAI_API_KEY=...
# OPENAI_MODEL=gpt-4o-mini   # o OPENAI_MODEL_ID

# BACKEND = "aws"  (alias: "bedrock")
AWS_REGION=us-east-1
# AWS_ACCESS_KEY_ID=... / AWS_SECRET_ACCESS_KEY=...  o AWS_BEARER_TOKEN_BEDROCK=...
BEDROCK_MODEL_ID_CLAUDE=global.anthropic.claude-sonnet-4-6
```

Smoke test del servidor MCP (sin notebook):

```bash
cd clase-07-MCP
python mcp_client.py
```

## Hardware (solo backend local / notebook 01)

`Qwen2.5-7B-Instruct` necesita ~14–16 GB VRAM o Apple Silicon con memoria unificada generosa (≥16 GB). La primera corrida descarga ~15 GB del modelo. Los backends **openai** / **aws** no requieren GPU.

## Cómo correr

```bash
jupyter notebook clase-07-MCP/01-tool-calling-review.ipynb
jupyter notebook clase-07-MCP/02-langgraph-tool-loop.ipynb
jupyter notebook clase-07-MCP/03-tool-registry-contracts.ipynb
jupyter notebook clase-07-MCP/04-mcp-client-server.ipynb
```

# Clase 7 — De tool calling a MCP (escalera)

## Secuencia de notebooks

1. `01-tool-calling-review.ipynb` — tool calling **bajo el capó** con `Qwen/Qwen2.5-7B-Instruct` + `apply_chat_template` (máxima visibilidad del prompt).
2. `02-langgraph-tool-loop.ipynb` — el mismo loop orquestado con **LangGraph** (`StateGraph` a mano, `max_steps`). Backend `cloud` (OpenAI) o `local` (Qwen).
3. `03-tool-registry-contracts.ipynb` — **registry** con contratos Pydantic, allowlist, timeouts y errores estructurados; mismo grafo, mejor ingeniería de tools.

MCP (cliente/servidor fuera de proceso) queda para un notebook posterior.

## Módulos de soporte

| Archivo | Rol |
|---|---|
| `tools.py` | Implementaciones HTTP (Open-Meteo + Frankfurter) |
| `llm_local.py` | Carga Qwen + parseo `<tool_call>` |
| `llm_cloud.py` | Chat OpenAI-compatible con `tools=` |
| `agent_graph.py` | `StateGraph` agent ↔ tools |
| `registry.py` | `ToolSpec` / `ToolRegistry` (notebook 03) |

## Entorno

```bash
conda env create -f clase-07-MCP/environment.yml
conda activate clase-07-mcp
```

O con pip:

```bash
pip install -r clase-07-MCP/requirements.txt
```

Para notebooks 02–03 en modo **cloud**, configurá en el `.env` de la raíz del repo (ver `.env.example`):

```bash
OPENAI_API_KEY=...
# opcional:
# OPENAI_MODEL=gpt-4o-mini
# OPENAI_BASE_URL=...
```

## Hardware (solo backend local / notebook 01)

`Qwen2.5-7B-Instruct` necesita ~14–16 GB VRAM o Apple Silicon con memoria unificada generosa (≥16 GB). La primera corrida descarga ~15 GB del modelo. El camino **cloud** de 02/03 no requiere GPU.

## Cómo correr

```bash
jupyter notebook clase-07-MCP/01-tool-calling-review.ipynb
jupyter notebook clase-07-MCP/02-langgraph-tool-loop.ipynb
jupyter notebook clase-07-MCP/03-tool-registry-contracts.ipynb
```

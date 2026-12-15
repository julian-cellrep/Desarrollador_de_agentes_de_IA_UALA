# Clase 8c — Mismo soporte, harness de producto (Claude)

La clase 08 implementa el workflow de tickets (7a) con **LangGraph**: estado tipado, aristas, checkpointer e `interrupt`.  
Esta clase **complementaria** pregunta: ¿qué pasa si lo montamos sobre un **harness de producto** (Claude Agent SDK) con **MCP + skills + hooks**?

No reemplaza a la 08: muestra el **trade-off**.

## Qué ganás / qué perdés (resumen)

| | LangGraph (clase 08) | Product harness (esta 08c) |
|--|----------------------|----------------------------|
| Control del flujo | FSM explícita (aristas) | El **modelo** elige tools; el skill solo orienta |
| Estado | `EstadoSoporte` + checkpoints por `thread_id` | Historial de chat del producto |
| HITL | `interrupt` + `Command(resume)` durable | Hook deniega `escalar_ticket` / UI del producto |
| Testeo de caminos | Enumerables | Difícil (política emergente) |
| Time-to-demo | Más código | Rápido si ya usás Claude Code / Agent SDK |
| Idempotencia / TOCTOU | En nodos + `tickets_db` | Igual: en el **MCP server** (se reusa `tickets_db`) |

## Contenido

| Path | Rol |
|------|-----|
| `apunte.md` | Marco: workflow vs agente-en-harness; tabla gains/losses |
| `clase-08c.ipynb` | Notebook: mapa, salvedades, demo Claude opcional |
| `chat_app.py` | Chat Streamlit con Claude Agent SDK (MCP + skill + hooks) |
| `.env.example` | Plantilla de credenciales (copiá a `.env` en esta carpeta) |
| `mcp_soporte/` | Server MCP (docs toy + tickets; reusa `tickets_db` de clase-08) |
| `soporte_lab/` | `cwd` del agente: `CLAUDE.md`, skill, hooks |

## Cómo correr

```bash
cd clase-08c-product-harness-soporte
conda env create -f environment.yml   # o: pip install -r requirements.txt
conda activate clase-08c-soporte
cp .env.example .env                  # Claude: API key o Bedrock
```

### Notebook

```bash
jupyter notebook clase-08c.ipynb
```

### Chat Streamlit

```bash
streamlit run chat_app.py
```

El agente usa `soporte_lab/` (skill + hooks) y el MCP de tickets.  
Credenciales: **solo** el `.env` de esta carpeta (no hace falta el de la raíz del repo).

- Claude (una de las dos):
  - `ANTHROPIC_API_KEY`, o
  - `CLAUDE_CODE_USE_BEDROCK=1` + `AWS_REGION` (p.ej. `us-east-2`) y credenciales en `~/.aws`
**Crear / escalar:** el agente propone (`proponer_crear_ticket` / `proponer_escalamiento`); Streamlit confirma y escribe con `tickets_db`. El hook deniega `crear_ticket` y `escalar_ticket` al agente.  
En el sidebar podés apagar `CLAUDE.md`/hooks y el skill para comparar.

## Relación con el resto del curso

- **7a**: workflow de soporte (router, tools, idempotencia).
- **07c**: product harnesses (Cursor/Claude) como host genérico.
- **08**: mismo dominio en LangGraph + HITL + MCP read-only.
- **08c**: mismo dominio en Claude Agent SDK (MCP con escrituras + skill + gate hook).

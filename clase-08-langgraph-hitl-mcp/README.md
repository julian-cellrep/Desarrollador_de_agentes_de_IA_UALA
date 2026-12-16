# Clase 08 — LangGraph, human-in-the-loop y MCP

Material de la clase: grafo con estado, checkpoints, `interrupt` / `Command(resume)` y MCP.

## Contenido de esta carpeta

- `apunte.md`: marco teórico (fuentes, diagramas, correspondencia con el notebook).
- `clase-07.ipynb` / `clase-07-ejecutada.ipynb`: notebook de la clase (y corrida de referencia).
- `tickets_db.py`: sistema de tickets (SQLite); escrituras idempotentes.
- `servidor_tickets_mcp.py` / `servidor_malicioso_mcp.py`: MCP de tickets y demo de tool poisoning.
- `grafo_soporte.py`: grafo completo extraído del notebook (para el chat).
- `chat_app.py`: **chat Streamlit** que enseña camino de nodos, `EstadoSoporte`, HITL y `thread_id`.
- `requirements.txt` / `environment.yml`: dependencias.

Al correr el notebook o el chat se crean `tickets_clase10.db`, `checkpoints_clase10.db` y/o `checkpoints_chat.db`. No están versionados.

## Requisito: Python 3.11+

```bash
conda env create -f environment.yml
conda activate clase-07b-langgraph
# o: pip install -r requirements.txt
```

Credenciales AWS/Bedrock: `.env` en esta carpeta o en la raíz del repo (`AWS_REGION`, `BEDROCK_MODEL_ID_CLAUDE`, etc.).

## Chat Streamlit (camino + estado + HITL)

Desde esta carpeta:

```bash
streamlit run chat_app.py
```

Qué muestra (a propósito distinto del chat de la clase 08c):

| Panel | Qué enseña |
|---|---|
| Camino (auditoría) | Qué nodos corrieron: `clasificar → recuperar → …` |
| EstadoSoporte | Intención, chunks, propuesta, decisión, error |
| Interrupt | Pausa en `nodo_aprobar`; reanuda con `Command(resume=…)` |
| Sidebar `thread_id` | Checkpoints por hilo (`SqliteSaver`) |

Pruebas sugeridas: pregunta de docs → RAG; “¿cómo está el ticket #1?” → consultar; después “lo quiero escalar, hace mucho” (el host manda `historial` completo, sin repetir el número) → formulario aprobar / editar / rechazar.

El chat usa un corpus toy por overlap de tokens (sin Chroma) para que el foco sea el grafo, no el índice. El **historial de chat lo posee el host** (Streamlit) y lo reinyecta en cada `invoke`; el checkpointer del grafo no es la memoria conversacional del LLM.

## Notebook

```bash
jupyter notebook clase-07.ipynb
```

## Servidor MCP

```bash
TICKETS_USUARIO=ana npx @modelcontextprotocol/inspector python servidor_tickets_mcp.py
```

El usuario (`TICKETS_USUARIO`) lo fija quien lanza el servidor, nunca el modelo.

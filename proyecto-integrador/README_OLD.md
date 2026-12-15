# Trabajo Práctico Final Integrador

## Objetivo

Construir con lo visto en las clases un sistema de software que combine:

1. Un pipeline **RAG** (ingesta → recuperación → generación sustentada con citas a fuentes) sobre un corpus documental.
2. Un **flujo con agentes/herramientas** que, además de consultar el corpus, pueda invocar al menos una herramienta externa (API, función, o servicio simulado) de forma controlada y trazable.
3. El sistema **desplegado**: expuesto vía API (FastAPI) y accesible mediante una demo (por ejemplo, Streamlit o un cliente de prueba).

Es un **único trabajo práctico, igual para todos los participantes** — no hay elección de dominio o dataset propio. El dominio y el corpus de referencia los fija el cuerpo docente y son los mismos para toda la cohorte, de modo que el material de clase (slides, notebooks, ejemplos) es directamente aplicable al TP.

## Dominio y dataset de referencia

**Corpus: MDN Web Docs — JavaScript Guide** (Mozilla Developer Network), licencia **CC-BY-SA 2.5**.

- Repositorio: [github.com/mdn/content](https://github.com/mdn/content)
- Subconjunto a usar: [`files/en-us/web/javascript/guide/`](https://github.com/mdn/content/tree/main/files/en-us/web/javascript/guide) — 28 subtemas (closures, prototipos, promesas, iteradores, módulos, etc.), cada uno como un archivo `index.md`.
- Para bajarlo sin clonar el repo completo (es grande): usar `git sparse-checkout`, o descargar la carpeta puntual vía la API de GitHub (`gh api repos/mdn/content/contents/files/en-us/web/javascript/guide`) y los `raw.githubusercontent.com/...index.md` de cada subtema.
- Documentos en **inglés** — es intencional: el corpus real de muchas organizaciones también lo está, y resolverlo agrega una variable más (¿el LLM responde en español sobre un corpus en inglés? ¿hace falta traducir en la ingesta?).
- Licencia CC-BY-SA 2.5: se puede usar, adaptar y redistribuir con atribución a Mozilla Contributors — mantener esa atribución en cualquier material que se comparta fuera de la cursada.

## Sistema de tickets (herramientas del agente)

Cuando el RAG no encuentra evidencia suficiente, en vez de solo devolver un mensaje, **abre un ticket de soporte** automáticamente. Esa es, concretamente, la decisión "RAG vs. herramienta externa" de la Clase 8.

Persistencia en **SQLite** (`tickets.db`, un archivo local — sin infraestructura externa, igual para toda la cohorte). Tabla mínima: `id`, `pregunta`, `contexto_recuperado` (qué trajo el RAG antes de fallar, aunque no haya alcanzado), `estado` (`abierto` / `escalado` / `resuelto`), `motivo_escalamiento`, `fecha_creacion`.

Tres herramientas sobre esa tabla:

1. `crear_ticket(pregunta, contexto_recuperado)` — se invoca automáticamente cuando el pipeline RAG no supera el umbral de evidencia. No requiere aprobación humana (solo registra, no actúa sobre nada externo).
2. `consultar_estado_ticket(ticket_id)` — herramienta de **solo lectura**.
3. `escalar_ticket(ticket_id, motivo)` — **modifica estado** (acción real, no solo lectura). No requiere aprobación humana a diferencia de lo visto en clase.

## Setup e ingesta (`setup.py`)

El repositorio debe incluir un archivo `setup.py` que prepare el entorno para poder usar el sistema sin pasos manuales adicionales. Al ejecutarlo (`python setup.py`) debe realizar, como mínimo:

1. Descarga / preparación del corpus de referencia (MDN JavaScript Guide).
2. Toda la **ingesta del RAG**: chunking, embeddings e indexación en el store vectorial que use el proyecto.
3. Inicialización de lo necesario para arrancar (por ejemplo, crear `tickets.db` y cualquier otro artefacto local).

Después de correr `setup.py`, debe ser suficiente levantar la API y el frontend para empezar a usarlo.

## Script de arranque (front + backend)

Además del `setup.py`, el proyecto debe incluir un script `start.sh` que, al ejecutarlo, **levante juntos el backend (API) y el frontend**.

## Estructura de directorios esperada

Estructura clásica sugerida (puede variar en nombres internos, pero la separación `backend` / `frontend` / `data` y los scripts de raíz deben quedar claros):

```text
proyecto-integrador/
├── README.md
├── requirements.txt
├── .env.example
├── setup.py                 # Ingesta RAG + inicialización
├── start.sh                 # Levanta backend + frontend
├── informe.md               # Informe breve de entrega
│
├── backend/
│   ├── __init__.py
│   ├── main.py              # App FastAPI (monta rutas)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # Endpoint POST /predict
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py         # Grafo LangGraph
│   │   ├── nodes.py         # Nodos del grafo
│   │   └── tools.py         # Tools de tickets
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingest.py        # Chunking / embeddings / indexación
│   │   ├── retriever.py     # Recuperación sobre el vector store
│   │   └── embeddings.py
│   └── db/
│       ├── __init__.py
│       └── tickets.py       # Acceso a tickets.db
│
├── frontend/
│   └── app.py               # Streamlit (solo habla con la API)
│
└── data/
    ├── raw/                 # Corpus MDN descargado
    ├── vectorstore/         # Índice / embeddings persistidos
    └── tickets.db           # SQLite de tickets (creado por setup.py)
```

## Frontend y backend desacoplados (API)

El frontend y el backend **deben estar desacoplados mediante una API**. Aunque la demo sea Streamlit (u otro cliente), **no** se debe invocar el grafo de LangGraph directamente desde la UI: toda interacción pasa por HTTP.

La API (FastAPI u otro framework) debe exponer un endpoint llamado `**predict**` con este contrato:

### Request

`POST /predict` — cuerpo JSON (diccionario) con:

| Campo     | Tipo    | Descripción                                      |
|-----------|---------|--------------------------------------------------|
| `prompt`  | string  | Pregunta o mensaje del usuario                   |
| `history` | list    | Historial de conversación (mensajes previos)     |
| `debug`   | bool    | Si es `true`, la respuesta incluye el estado final del grafo |

Ejemplo de request:

```json
{
  "prompt": "¿Qué es un closure en JavaScript?",
  "history": [
    {"role": "user", "content": "Hola"},
    {"role": "assistant", "content": "Hola, ¿en qué puedo ayudarte?"}
  ],
  "debug": true
}
```

### Response

| Campo      | Tipo   | Descripción                                                                 |
|------------|--------|-----------------------------------------------------------------------------|
| `response` | string | Texto a mostrar al usuario                                                  |
| `state`    | object | Estado final del grafo (solo presente / relevante cuando `debug` es `true`) |

Ejemplo de response con `debug: true`:

```json
{
  "response": "Un closure es una función que recuerda el entorno léxico en el que fue creada...",
  "state": {
    "messages": ["..."],
    "retrieved_docs": ["..."],
    "ticket_id": null,
    "route": "rag"
  }
}
```

Ejemplo de response con `debug: false` (sin exponer el estado interno):

```json
{
  "response": "Un closure es una función que recuerda el entorno léxico en el que fue creada..."
}
```

### Diagrama de arquitectura

```mermaid
flowchart LR
  subgraph Cliente
    UI[Frontend<br/>Streamlit u otro]
  end

  subgraph API
    EP["POST /predict<br/>prompt · history · debug"]
  end

  subgraph Backend
    G[Grafo LangGraph<br/>RAG + herramientas]
    V[(Vector store)]
    T[(tickets.db)]
  end

  UI -->|"HTTP JSON"| EP
  EP --> G
  G --> V
  G --> T
  G -->|"response (+ state si debug)"| EP
  EP -->|"JSON"| UI
```

Flujo resumido: el usuario escribe en el frontend → el cliente llama a `POST /predict` → la API ejecuta el grafo → se responde con `response` (y `state` si `debug=true`) → el frontend solo renderiza esa respuesta.

## Informe

Además de la arquitectura, las decisiones técnicas, los costos y los riesgos, el informe **debe describir el proceso de mejora del RAG**: no alcanza con decir que “se evaluó”; hay que mostrar un ciclo medible de baseline → cambio → re-medición.

Como mínimo, el informe tiene que dejar claro:

1. **Dataset de evaluación**: cómo se armó (preguntas single-chunk, multi-chunk y fuera de dominio; No evaluar con las mismas consultas con las que se calibró el umbral.
2. **Métricas usadas** para medir performance (recuperación y/o generación).
3. **Performance inicial (baseline)** del pipeline antes de las mejoras, con números concretos.
4. **Estrategias / técnicas aplicadas** para mejorar, y **performance después**, idealmente con una comparación antes/después (y, si aplica, un intervalo bootstrap para no confundir ruido con mejora real).

### Ejemplos de métricas

**Recuperación** (sobre el top-k vs. chunks esperados):

| Métrica | Qué responde |
|---------|--------------|
| **Hit rate@k** | ¿Llegó al menos un chunk relevante? |
| **Recall@k** | ¿Qué fracción de los chunks relevantes llegó? |
| **Precision@k** | ¿Qué fracción de lo recuperado era relevante? |
| **MRR** | ¿Qué tan arriba apareció el primer chunk correcto? |
| **nDCG@k** | Ranking ponderado por posición (común en benchmarks como BEIR; opcional) |

Conviene reportar también **por tipo de pregunta** (p. ej. hit rate/MRR en single-chunk, recall en multi-chunk), no solo el promedio global.

**Generación** (estilo RAGAS):

| Métrica | Qué responde |
|---------|--------------|
| **Fidelidad** (*faithfulness*) | ¿Lo que afirma la respuesta está sostenido por el contexto? |
| **Relevancia de la respuesta** (*answer relevance*) | ¿La respuesta contesta la pregunta? |
| **Relevancia del contexto** (*context relevance*) | ¿El contexto traído es el necesario (sin ruido de más)? |
| **Abstención** | Tasa de abstenciones correctas fuera de dominio y de abstenciones indebidas cuando sí había evidencia |

### Ejemplos de técnicas de mejora

No hace falta aplicar todas; sí hace falta **elegir, medir y justificar**. Ejemplos vistos en clase:

- **Ingesta / chunking**: tamaño y solapamiento; chunking por tokens; chunking semántico; chunking con LLM; metadata e ids para trazabilidad y citas.
- **Recuperación base**: espacio coseno, calibración de **umbral de similitud**, `top-k`, filtrado por metadata.
- **Arquitectura del prompt / contexto**: prompt delimitado con abstención; presupuesto de tokens; orden de chunks (evitar *lost in the middle*); citas validadas.
- **Mejoras de recuperación**: **query rewriting**; **multi-query** con fusión **RRF**; **búsqueda híbrida** (BM25 + semántica + RRF); **reranking** (p. ej. Cohere Rerank); recuperación jerárquica o expansión por entidades/grafo cuando el corpus lo justifique.

El hilo conductor del informe es: *qué medimos → cómo estaba al inicio → qué cambiamos → cómo quedó (y si la diferencia es creíble)*.

## Entrega final

- Repositorio del proyecto documentado (README con instrucciones de instalación y ejecución).
- Archivo `setup.py` que deja el sistema listo para usar (ingesta RAG incluida).
- API funcionando localmente (o desplegada) con el endpoint `predict` documentado y el frontend consumiéndola (sin llamadas directas al grafo).
- Demo accesible (Streamlit u otro cliente) para probar el flujo RAG + agente.
- Informe breve según la sección anterior (arquitectura, mejora del RAG con métricas y antes/después, costos y riesgos).
- Exposición individual del trabajo ante la cátedra.

## Requisitos de aprobación del TP

Cumplir con el objetivo funcional (RAG + agente + despliegue) apoyándose en el material de cada clase, y exponer el trabajo final.

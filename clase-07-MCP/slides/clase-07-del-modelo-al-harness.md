---
marp: true
paginate: true
theme: default
size: 16:9
header: "Clase 7 · Del modelo al harness"
footer: "Desarrollador de agentes de IA"
style: |
  section { font-size: 28px; }
  h1 { font-size: 42px; }
  h2 { font-size: 34px; }
  code { font-size: 0.85em; }
  table { font-size: 0.85em; }
  section.lead h1 { font-size: 48px; }
  section.section-title { text-align: center; }
  section.section-title h1 { font-size: 44px; }
---

<!-- _class: lead -->

# Clase 7

## Del modelo al harness

### Scaffolding de agentes robustos

Modelo crudo → tool calling → loop → contracts → MCP → host → contexto → verify → sandbox → **tu harness**

---

# Tesis de la clase

Un agente desplegable **no es solo el LLM**.

```text
agente = modelo + harness
```

La fiabilidad sale de la **infraestructura de ejecución**: loop, contracts, Action, contexto, lifecycle y verificación.

MCP es un **ladrillo** (Action estándar). El **edificio** es el harness.

---

# Escalera 01 → 14 (capas del scaffold)

| # | Capa | Notebook |
|---|------|----------|
| 01–03 | Visibilidad → loop → contracts | tool calling, LangGraph, registry |
| 04–05 | Action estándar | MCP stdio / HTTP+SSE |
| 06–07 | Quién decide la política | host vs protocolo; Cursor / Claude |
| 08–10 | Contexto y Action avanzada | economía, deferred, code-exec |
| 11–13 | Blueprint + gobernanza | Guo/Meng, hooks, sandbox |
| 14 | Entrega | capstone LangGraph |

---

# Dónde entra MCP

```text
Observation → Context → Model → Action → Verify → State → Loop
                              ↑
                         MCP vive acá
```

- **MCP:** discovery + ejecución de tools fuera del proceso (stdio o HTTP/SSE).
- **Host / harness:** qué schemas ve el modelo, skills, permisos, logging, hooks, sandbox.
- El modelo **nunca** “instala MCP”: solo ve lo que el host inyecta.

---



# S01 — Tool calling bajo el capó

### Notebook `01`

---

# S01 · Idea clave

Tool calling = **prompt engineering + schemas + tokens especiales**.

1. El modelo **propone** una llamada (texto / JSON).
2. El **runtime externo** parsea y ejecuta.
3. El resultado vuelve como `role=tool`.
4. El modelo **nunca** ejecuta tools solo.

---

# S01 · Ciclo fundamental

```text
mensajes (+ schemas)
    → apply_chat_template / API
    → generación
    → parse tool_call
    → execute (host)
    → reinject role=tool
    → nueva generación
```

Los schemas **consumen contexto** antes de la pregunta.

---

# S01 · Demo (idea)

Con tools, el template inserta JSON Schema en el prompt.

```text
<tool_call>
{"name":"convert_currency",
 "arguments":{"amount":100,"from_currency":"USD","to_currency":"EUR"}}
</tool_call>
```

Resultado reinyectado → respuesta natural:

> 100 USD ≈ 92.58 EUR según la tasa actual.

---



# S02 — LangGraph: automatizar el loop

### Notebook `02`

---

# S02 · Idea clave

El loop manual se vuelve un `StateGraph` explícito.

```text
START → agent → (¿tool_calls?) → tools → agent → …
                    ↓ no / max_steps
                   END
```

Estado mínimo: `messages`, `step`, `max_steps`.

LangGraph **no cambia** tool calling: aporta estado, routing y límites.

---

# S02 · Backend = adaptador

| Backend | Rol |
|---------|-----|
| `openai` | API cloud |
| `aws` / Bedrock | Claude vía AWS |
| `local` | Qwen + template |

El **grafo** permanece igual. El harness empieza a ser portable.

---

# S02 · Demo

Traza FX típica:

1. Paso 1: `convert_currency(100, USD→EUR)`
2. Paso 2: respuesta final ≈ 92.58 EUR

Con `max_steps=1`:

```text
max_steps=1 alcanzado → END
```

(propuesta sin ejecutar, o corte controlado)

---



# S03 — Registry y contracts

### Notebook `03`

---

# S03 · Idea clave

Hardcodear schemas + handlers = frágil.

`ToolRegistry` = fuente única:

- Pydantic → schema **y** validación
- allowlist (mínimo privilegio + menos contexto)
- errores como `role=tool` estructurados (el grafo no cae)

Versión in-process de `tools/list` + `tools/call`.

---

# S03 · Demo

Argumentos inválidos:

```json
{"error": "validation_error", "detail": "... amount=-5 / falta to_currency"}
```

Sesión FX-only:

- Modelo solo ve `convert_currency`
- Clima → `tool_not_allowed`

---



# S04 — MCP stdio

### Notebook `04`

---

# S04 · Idea clave

Action sale del proceso del agente.

```text
Cliente (host)  ──stdio JSON-RPC──►  Server MCP
   spawn process                      tools/list
   tools/call                         tools/call
```

- MCP **≠ REST**: no hay URL por tool ni status HTTP.
- El cliente **lanza** el server; vive y muere con la sesión.
- `MCPToolBridge` adapta schemas MCP ↔ LLM y da API síncrona a LangGraph.

---

# S04 · Demo

```text
initialize → list_tools() → call_tool("convert_currency", …)
```

En el grafo, cambio mínimo:

```python
tools = bridge.list_openai_tools()
run_tool = bridge.call
# mismo StateGraph
```

---



# S05 — MCP HTTP / SSE

### Notebook `05`

---

# S05 · Idea clave: spawn vs connect

| | **stdio** | **HTTP/SSE** |
|---|-----------|--------------|
| Ciclo de vida | 1 proceso / sesión | server larga vida |
| Cliente | **spawnea** | **conecta** a URL |
| Uso típico | local, simple | multi-cliente, deploy |

SSE = **cable de sesión** MCP, no una API REST por tool.

---

# S05 · Demo

```bash
python -m mcp_host.server_http --port 8765
# SSE: http://127.0.0.1:8765/sse
```

```python
MCPHttpBridge(..., allowed_tools=["convert_currency"])
```

FX funciona · clima denegado (filtro = visibilidad **y** ejecución).

---



# S06 — Host vs protocolo

### Notebook `06`

---

# S06 · Separación crítica

**Protocolo MCP:** mensajes, roles cliente/server, transporte.

**Host / harness:**

- qué servers conectar
- qué schemas inyectar
- skills / system prompt
- permisos, logging, loop, hooks

`tools/list` **descubre** — no obliga a poner todo en el contexto.

---

# S06 · Quiz (resuelto)

1. ¿Quién mete 80 schemas en el prompt? → **El host**
2. ¿Hay que exponer todo lo descubierto? → **No**
3. ¿Skill ≡ MCP tool? → **No** (instrucción vs función invocable)

El notebook + LangGraph **ya es un harness mínimo**. Cursor / Claude Code ocupan el mismo rol a escala producto.

---

# S06 · Diagrama

```text
┌──────────── Host / harness ────────────┐
│  prompt · skills · allowlist · hooks   │
│  LangGraph loop · logging              │
│         │                              │
│    MCP client(s)                       │
└─────────┼──────────────────────────────┘
          ├─► Server A (FX)
          └─► Server B (weather)
```

---



# S07 — Harnesses de producto

### Notebook `07`

---

# S07 · Cursor / Claude Code como host

| Pieza | Qué es |
|-------|--------|
| `AGENTS.md` / rules | Convenciones → instrucciones |
| Skills | Procedimientos reutilizables (casi nunca tools) |
| MCP tools | Funciones tipadas ejecutables |

**Regla docente:** skills dicen *cómo trabajar*; tools hacen *acciones*.

---

# S07 · Hooks de producto ≠ `HookSet` del curso

| | Producto (Cursor / Claude) | Curso (`harness/hooks.py`) |
|---|---------------------------|----------------------------|
| Dónde | settings / config IDE | código del grafo |
| Quién ejecuta | el producto | LangGraph de la clase |
| Slots | eventos del producto | `before_tool`, `after_tool`, … |
| Capstone | **no** exigir config IDE | **sí** ≥2 políticas `HookSet` |

Misma idea (lifecycle / governance), distinto dueño y API.

---

# S07 · Demo / lab

1. Levantar `server_http`.
2. Configurar MCP en Cursor apuntando al SSE local.
3. Pedir: “convertí 10 USD a EUR”.
4. Verificar que el **host** propone la tool MCP.

(No hace falta screenshot: checklist + traza de tool call.)

---



# S08 — Economía de contexto

### Notebook `08`

---

# S08 · Dos costos

1. **Definiciones** de tools/skills en el prompt (antes de la pregunta).
2. **Resultados intermedios** que reaparecen en el transcript.

Discovery ≠ inyección total.

Primera defensa: filtro estático o **progressive disclosure**.

---

# S08 · Demo / intuición

```text
30 skills × 500 tokens ≈ 15.000 tokens
antes de la pregunta del usuario
```

Comparar en notebook:

- catálogo base
- inflado (`copies=40`)
- filtrado FX-only → `est_tokens`

---



# S09 — Deferred tool binding

### Notebook `09`

---

# S09 · Progressive disclosure runnable

Inicio barato: el modelo solo ve meta-tools.

```text
search_tools("currency")
  → bind_tools(["convert_currency"])
  → convert_currency(...)
```

`tools=` puede ser un **callable** y cambiar por turno.

La política es del **host**, no del modelo ni de MCP.

---

# S09 · Demo (costo)

```text
full catalog     → caro desde el turno 0
deferred start   → barato (solo meta-tools)
after bind       → subset real en contexto
```

Escala mejor que inyectar el catálogo completo.

---



# S10 — Code execution with MCP

### Notebook `10`

---

# S10 · Patrón Anthropic (didáctico)

Tools como **árbol de archivos** `servers/*.py`.

El modelo explora / importa wrappers; el código filtra o resume payloads.

Complementa deferred binding: el “bind” pasa a ser leer/importar.

⚠️ Executor in-process = **didáctico**, no sandbox de producción.

---

# S10 · Demo

```python
# script generado / explorado
from servers.fx import convert_currency
print(convert_currency(amount=100, ...))
```

Stdout mínimo al modelo:

```json
{"converted": 92.58, "rate": 0.9258}
```

sin reenviar el payload crudo completo.

---



# S11 — Blueprint del harness

### Notebook `11`

---

# S11 · Cuatro paradigmas (Guo)

1. Prompt engineering
2. Context / workflows
3. **Harness engineering** ← foco de esta clase
4. Agent-native training

---

# S11 · Seis responsabilidades de runtime (Guo)

```text
Observation → Context → Model → Action → Verify → State → Loop
```

| Pieza | En la clase |
|-------|-------------|
| Observation | delgada |
| Context | medio–fuerte (08–09) |
| Control loop | fuerte (02) |
| Action | fuerte (03–05, 10) |
| State | gap (stretch en 14) |
| Verification | gap → **S12** |

---

# S11 · Meng: `H = (E, T, C, S, L, V)`

| Letra | Significado |
|-------|-------------|
| **E** | Execution / entorno |
| **T** | Tool integration |
| **C** | Context management |
| **S** | State store |
| **L** | Lifecycle / hooks |
| **V** | Verification / evaluation |

Checklist para **autoevaluar** cualquier harness (incluido el capstone).

---

# S11 · Demo — score de ejemplo (base débil)

```text
E=.5  T=1.0  C=.8  S=.2  L=.2  V=.1
mean ≈ 0.47 / 1.00
```

Mensaje: priorizar **L y V**; mantener **S** como gap explícito hasta stretch.

---



# S12 — Verification hooks

### Notebook `12`

---

# S12 · L vs V

- **L (lifecycle):** *dónde* intervenir  
`before_model` · `after_model` · `before_tool` · `after_tool` · `on_error`
- **V (verification):** *qué política* instalás  
deny · assert · retry · budget

L = superficie · V = decisión de gobierno.

MCP ejecuta; el **host** gobierna.

---

# S12 · Flujo con hooks

```text
before_model → LLM → after_model
    → before_tool → execute / on_error → after_tool
```

Deny aunque el schema esté visible = defensa en profundidad.  
Assert en `after_tool` = semántica mínima del resultado.  
Budget = error legible para el modelo, no crash.

---

# S12 · Demo

Políticas típicas (FX-only):

- `deny_tools_except({"convert_currency"})`
- `assert_result_has_keys("convert_currency", {"converted","rate"})`
- `RunBudget` / límite de llamadas
- retry en runner flaky (`max_retries=3`)

Recordatorio: hooks de **producto** ≠ `HookSet` del curso (S07).

---



# S13 — Sandbox (conceptos)

### Notebook `13`

---

# S13 · Escalera de aislamiento

```text
in-process  →  subprocess  →  container  →  gVisor / microVM
   ↑ débil                              fuerte ↑
```

Docker mejora **E** (aislamiento).  
**No** reemplaza **V**, allowlists ni políticas de host.

---

# S13 · Lo que Docker solo no resuelve

- Prompt injection vía tools **permitidas**
- SSRF si el egress sigue abierto
- Supply chain
- Resultados incorrectos / incompletos
- Secretos en el prompt
- Cuotas y auditoría multi-tenant

---

# S13 · Perfil ilustrativo (no lab obligatorio)

```bash
docker run --network=none --memory=512m --cpus=1 \
  --read-only --tmpfs /tmp ...
```

Quiz rápido:

- `--network=host` ≈ casi sin aislamiento de red  
- Validar `converted` = **V**, no E  
- Docker **no** es must del capstone (S14)

---



# S14 — Capstone: tu mini-harness

### Notebook `14`

---

# S14 · Must (aprobar)

1. Control loop **LangGraph** (`max_steps`)
2. Action con tools de la clase (MCP opcional)
3. Context policy: filtro **o** deferred search→bind
4. ≥ **2** hooks / políticas (deny / assert / retry / budget)
5. Self-score E,T,C,S,L,V: **mean ≥ 0.6** y **L,V ≥ 0.5**

---

# S14 · Stretch / fuera de scope

**Stretch:** checkpoint JSON · Action vía MCP · stub human-approve  

**Fuera:** meta-harness · multi-agente · Docker obligatorio · taxonomía exhaustiva de surveys

---

# S14 · Secuencia de entrega

1. Elegir política de contexto
2. Diseñar `HookSet`
3. Armar el grafo
4. Correr prompt FX + prompt mixto
5. Mostrar tool calls
6. Self-score + párrafo de gaps

Scaffold mínimo: FX filter + deny + budget + assert `converted`/`rate`.

---

# S14 · Self-score de ejemplo (umbral)

```text
E=.4  T=.9  C=.7  S=.2  L=.7  V=.7
mean = 0.60  →  pasa el umbral (ajustá con honestidad)
```

---



<!-- _class: section-title -->

# Cierre

---

# Checklist del harness

| Capa | Pregunta |
|------|----------|
| Loop | ¿StateGraph + `max_steps`? |
| Contracts | ¿Schemas / registry / errores estructurados? |
| Action | ¿MCP u otro bridge estable? |
| Host | ¿Quién elige qué ve el modelo? |
| Context | ¿Filtro o deferred? |
| L / V | ¿Slots + políticas? |
| Sandbox | ¿Qué aísla E — y qué deja V? |

---

# Mensaje final

MCP estandarizó **Action**.

El entregable de Clase 7 es el **scaffold**:

```text
modelo + harness → agente robusto
```

**Próximo paso:** entregar notebook 14; la próxima clase profundiza el harness LangGraph.

---

# Mapa rápido notebooks ↔ slides

| Slides | Notebook |
|--------|----------|
| S01–S03 | `01`–`03` |
| S04–S05 | `04`–`05` MCP |
| S06–S07 | `06`–`07` host / producto |
| S08–S10 | `08`–`10` contexto / code |
| S11–S13 | `11`–`13` blueprint / V / sandbox |
| S14 | `14` capstone |

Corridas con LLM: notebooks locales / `.env` — el deck usa demos **congeladas**.

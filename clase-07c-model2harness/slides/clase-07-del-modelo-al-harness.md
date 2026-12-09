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
  section.compact-table table { font-size: 0.62em; }
  section.compact-table h1 { font-size: 34px; }
  section.dense-evidence { font-size: 20px; }
  section.dense-evidence h1 { font-size: 32px; }
  section.dense-evidence p,
  section.dense-evidence li { font-size: 18px; line-height: 1.3; }
  section.dense-evidence table { font-size: 0.72em; }
  section.lead h1 { font-size: 48px; }
  section.section-title {
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
  }
  section.section-title h1 { font-size: 44px; }
  section.section-title h3 { font-weight: normal; }
  section.prompt-readable pre,
  section.prompt-readable code { font-size: 18px; line-height: 1.35; }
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

<!-- _class: dense-evidence -->

# ¿Por qué el harness? · evidencia

Mismo modelo, distinto harness → gaps de **dos dígitos** (Guo et al. / SWE-agent).

Los % = **task completion** (% de tareas resueltas), no accuracy de QA.  
**Terminal-Bench:** termina la tarea y pasa el verificador. **SWE-bench:** el patch hace pasar todos los tests (`% Resolved` / pass@1).

| Benchmark | Modelo fijo | Harness A → B | % tareas resueltas |
|-----------|-------------|----------------|--------------------|
| Terminal-Bench 2.0 | GPT-5.3-Codex | Terminus 2 → SageAgent | 64.7% → **78.4%** (+13.7) |
| Terminal-Bench 2.0 | Claude Opus 4.6 | Claude Code → Meta-Harness | 58.0% → **76.4%** (+18.4) |
| Terminal-Bench 2.0 | Gemini 3.1 Pro | Gemini CLI → TongAgents | 59.4% → **80.2%** (+20.8) |
| SWE-bench | GPT-4 Turbo | RAG → SWE-agent (ACI) | 1.3% → **12.5%** |

Contraste *scaling* (Guo): LLaMA 70B → 405B ≈ **4×** compute → **+~2–3 pp** en MMLU / GSM8K (conocimiento, no agentic).

Cuello de botella agentic ≈ **runtime**, no solo tamaño del modelo.  
(Leaderboards: correlación fuerte; no siempre ablación causal.)

---

# El loop del harness (runtime)

```text
Observation → Context → Model → Action → Verify → State → Loop
```

| Etapa | Qué hace el harness |
|-------|---------------------|
| **Observation** | Entrada cruda: user, tool result, evento |
| **Context** | Qué inyectás al modelo este turno |
| **Model** | Propone texto / tool_calls (no ejecuta) |
| **Action** | El host ejecuta (API, MCP, código, …) |
| **Verify** | Deny, assert, retry, budget, approve |
| **State** | Transcript, contadores, memoria |
| **Loop** | Volvé a Context hasta stop / `max_steps` |

El modelo solo piensa. El **harness** observa, empaqueta, actúa, verifica y recuerda.

---

# Roadmap · Guo — 4 paradigmas

1. Prompt engineering  
2. Context / workflows  
3. **Harness engineering** ← foco de Clase 7  
4. Agent-native training  

Las **6 responsabilidades** de runtime de Guo = el loop de la slide anterior  
(Observation, Context, Control loop / Model, Action, State, Verification).

---

# Roadmap · Meng — `H = (E, T, C, S, L, V)`

| Letra | Significado | Pregunta |
|-------|-------------|----------|
| **E** | Execution / entorno | ¿Dónde corre Action? |
| **T** | Tool integration | ¿Cómo se descubren y llaman tools? |
| **C** | Context management | ¿Qué ve el modelo? |
| **S** | State store | ¿Qué persistís entre turnos? |
| **L** | Lifecycle / hooks | ¿Dónde podés intervenir? |
| **V** | Verification | ¿Qué políticas aplicás? |

Checklist del **capstone** (notebook 14, **opcional**). Hoy es el mapa; en S11 medimos gaps.

---

# Dónde entra MCP

```text
Observation → Context → Model → Action → Verify → State → Loop
                              ↑
                         MCP vive acá
```

- **MCP:** discovery + ejecución de tools fuera del proceso (stdio o HTTP/SSE) = **Action** estándar.
- **Host / harness:** Context, Verify, State, loop, skills, permisos, logging.
- El modelo **nunca** “instala MCP”: solo ve lo que el host inyecta.

Un ladrillo del edificio — no el título de la clase.

---

# Escalera 01 → 14 (sobre el mapa)

| # | Fortalece | Notebooks |
|---|-----------|-----------|
| 01–03 | Model visible + Control loop + contracts (**T** in-process) | tool calling, LangGraph, registry |
| 04–05 | **Action** vía MCP | stdio / HTTP+SSE |
| 06–07 | Host dueño del loop (producto) | host vs protocolo; Cursor / Claude |
| 08–09 | **Context** (economía, deferred) | tokens, search→bind |
| 10 | **Action** variant (code-exec) | FS + sandbox didáctico |
| 11–13 | Mapa profundo + **L/V** + **E** | blueprint, hooks, sandbox |
| 14 | Ensamblá y scoreá Meng (**opcional**) | capstone LangGraph |

Cada notebook contesta: *¿qué caja del loop acabamos de reforzar?*

---

<!-- _class: section-title -->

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

# S01 · Demo: mismo chat, con y sin `tools=`

Salida de `tokenizer.apply_chat_template` en notebook `01` (mismas `messages`).

| | Longitud (chars) |
|---|---|
| **Sin tools** | 241 |
| **Con tools** | 2498 |
| **Delta** | +2257 |

User idéntico. Con tools, el template mete `# Tools` / `<tools>` **en el system** antes de generar nada.  
(En el notebook está el dump completo en una línea; acá lo partimos para poder leerlo.)

---

<!-- _class: prompt-readable -->

# S01 · `=== PROMPT SIN tools ===`

```text
=== PROMPT SIN tools ===
<|im_start|>system
Sos un asistente útil. Usá las herramientas disponibles
cuando necesites datos reales (clima o tipo de cambio).
No inventes números.<|im_end|>
<|im_start|>user
¿Cuánto son 100 USD en euros?<|im_end|>
<|im_start|>assistant
=== fin ===
```

Solo system + user. **No hay schemas.**

---

<!-- _class: prompt-readable -->

# S01 · `=== PROMPT CON tools ===` (estructura)

Mismo system verbal + **bloque inyectado** (salida real del notebook, tipografiada):

```text
<|im_start|>system
Sos un asistente útil. ... No inventes números.

# Tools
You may call one or more functions...
... signatures within <tools></tools> ...
<tools>
  { convert_currency ... }      ← schema FX
  { get_current_temperature }   ← schema clima
  { get_temperature_date }      ← schema clima+fecha
</tools>
... devolver JSON dentro de <tool_call>...</tool_call>
<|im_end|>
<|im_start|>user
¿Cuánto son 100 USD en euros?<|im_end|>
```

El user **no cambió**. Cambió el **system** (+2257 chars).

---

<!-- _class: prompt-readable -->

# S01 · Un schema real del bloque `<tools>`

`convert_currency` tal como queda en el prompt (pretty-print del JSON del notebook):

```json
{
  "name": "convert_currency",
  "description": "Convert ... Frankfurter API ... NOT weather.",
  "parameters": {
    "type": "object",
    "properties": {
      "amount": { "type": "number" },
      "from_currency": { "type": "string" },
      "to_currency": { "type": "string" }
    },
    "required": ["amount", "from_currency", "to_currency"]
  }
}
```

Más dos schemas de clima en el mismo `<tools>`. Todo eso **ya está en contexto** antes del primer token.

---

# S01 · Después: el modelo propone, el host ejecuta

Con ese prompt, la generación típica es un `<tool_call>` (no la respuesta final):

```text
<tool_call>
{"name":"convert_currency",
 "arguments":{"amount":100,"from_currency":"USD","to_currency":"EUR"}}
</tool_call>
```

El host ejecuta → `role=tool` → nueva generación → p.ej. *100 USD ≈ 92.58 EUR*.

---

<!-- _class: section-title -->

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

LangGraph **no cambia** tool calling: aporta estado, routing y límites = primer **harness** visible.

---

# S02 · Una vuelta = el loop Guo

```text
Observation → Context → Model → Action → Verify → State → Loop
```

| Etapa | En notebook `02` |
|-------|------------------|
| Observation | user, o resultados `role=tool` |
| Context | **todo** `messages` (+ schemas) otra vez |
| Model | nodo `agent` → texto y/o `tool_calls` |
| Action | nodo `tools` ejecuta (host) |
| Verify | casi vacío: solo `max_steps` |
| State | append assistant + tool(s) |
| Loop | vuelve a `agent` con prompt **más gordo** |

---

# S02 · El Context no se resetea

Tras Action, el próximo Model ve el historial completo:

```text
system
user
assistant  tool_calls=[...]
tool       name=convert_currency   ← resultado reinyectado
tool       ...
assistant  ← respuesta final (o más tools)
```

Sin ese transcript, el modelo **no** sabría qué devolvió la tool.  
Por eso cada vuelta reenvía Observation anterior + State.

---

# S02 · Demo FX: tokens que crecen

Traza real del notebook (`local`):

```text
######## agent step 1/6 ########
prompt_tokens=660
tool → convert_currency(100 USD→EUR) → converted=92.58

######## agent step 2/6 ########
prompt_tokens=782
→ "100 USD son aproximadamente 92.58 euros..."
(sin tool_calls → END)
```

**+122 tokens** entre vueltas: schemas + `tool_calls` + JSON de la tool ya van en Context.

---

# S02 · Varias tool_calls en un solo Model

El modelo puede proponer **varias** llamadas en un mensaje. El host las corre (en este grafo, en un `for` — batch ≠ paralelo).

Clima (notebook): 2 tools → Context salta **660 → 969**.

Mixto (FX + 2 clima):

```text
assistant tools=['convert_currency',
                 'get_current_temperature',
                 'get_temperature_date']
tool × 3
prompt_tokens: 683 → 1123
```

Más Action ⇒ próximo Context **mucho** más caro.

---

# S02 · `max_steps` = Verify delgado

Cuenta **pasos de Model** (`agent`), no cantidad de tools.

```text
######## agent step 1/1 ########
assistant tool_calls=[convert_currency]
(max_steps=1 alcanzado → END)
```

La tool quedó **propuesta** y no se ejecutó.  
Eso es un freno de Loop, no validación de args/resultados → gap que llenan S03 / S12.

---

<!-- _class: section-title -->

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

# S03 · Una tool = un `ToolSpec`

Contrato único en [`common/registry.py`](../common/registry.py):

```python
@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]  # → schema LLM + validación
    fn: Callable[..., Any]       # implementación
    tags: tuple[str, ...] = ()
    timeout_s: float = 20.0
```

`ToolRegistry` registra specs → `list_openai_tools()` / `call()` con allowlist y errores estructurados.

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

<!-- _class: section-title -->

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

# S04 · `ToolSpec` ↔ `@mcp.tool`

Misma Action, distinto empaquetado: registro in-process vs server MCP.

| `ToolSpec` / registry | FastMCP / MCP `Tool` |
|-----------------------|----------------------|
| `name` | `name=` / nombre de la fn |
| `description` | docstring / `description=` |
| `args_model` (Pydantic) | firma + types → `inputSchema` |
| `fn` | cuerpo de `@mcp.tool` |
| `tags` | **no** first-class → `meta={"tags": [...]}` |
| `list_openai_tools()` / `call()` | `tools/list` / `tools/call` |
| allowlist en registry | filtro en el **host** (`allowed_tools`) |

El protocolo estandariza descubrimiento + llamada. Tags y allowlist siguen siendo **política del harness**.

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

<!-- _class: section-title -->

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

<!-- _class: section-title -->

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

<!-- _class: section-title -->

# S07 — Harnesses de producto

### Notebook `07`

---

# S07 · Cursor / Claude Code como host

| Pieza | Qué es |
|-------|--------|
| `AGENTS.md` / `CLAUDE.md` / rules | Convenciones → instrucciones de proyecto |
| Skills (`SKILL.md`) | Procedimientos reutilizables (casi nunca tools) |
| Tools built-in del harness | FS, shell, búsqueda, … (vienen con el producto/SDK) |
| MCP tools | Funciones tipadas de **tus** servers |

**Regla docente:** skills dicen *cómo trabajar*; tools hacen *acciones*.

---

# S07 · ¿Dónde entran los skills en el contexto?

El host arma el prompt de **cada turno**. Vista simplificada:

```text
┌─ system / host ─────────────────────────────────────┐
│  AGENTS.md / CLAUDE.md / rules                      │
│  catálogo de skills: name + description  ← barato   │
│  tools=  [built-in…] + [MCP schemas…]               │
└─────────────────────────────────────────────────────┘
┌─ messages (transcript) ─────────────────────────────┐
│  user / assistant / tool results                    │
│  (+ cuerpo de SKILL.md si se activó este turno)     │
└─────────────────────────────────────────────────────┘
```

**No** van todos los `SKILL.md` enteros desde el turno 0.  
Solo el **índice** (nombre + descripción) está siempre a mano.

---

# S07 · Carga dinámica de skills (por turno)

Progressive disclosure (Cursor y Claude Code / Agent SDK):

| Momento | Qué entra al contexto |
|---------|------------------------|
| Siempre | `name` + `description` de cada skill descubierto |
| Cuando aplica | cuerpo de `SKILL.md` (automático, `/skill`, o tool `Skill`) |
| Después | `references/` / archivos que el skill indica → vía Read |

Cómo se “enciende” en un turno:

1. El modelo ve el catálogo barato y decide que hace falta.  
2. El host **inyecta** el cuerpo del skill (o Claude llama la tool `Skill`).  
3. Turnos siguientes pueden seguir con ese procedimiento sin re-listar N skills enteros.

Misma idea que deferred binding (S09): disclosure bajo demanda.

---

# S07 · Tools built-in del harness (no MCP)

Además de MCP, el producto ya trae un catálogo propio. Lo esencial:

| | **Cursor** (IDE / SDK) | **Claude Code** (CLI / Agent SDK) |
|--|------------------------|-------------------------------------|
| Leer / escribir | `Read`, `Write`, `StrReplace`/`Edit`, `Delete` | `Read`, `Write`, `Edit`, `NotebookEdit` |
| Buscar | `Grep`, `Glob`, `SemanticSearch` | `Grep`, `Glob` (y a veces `LSP`) |
| Shell | `Shell` | `Bash` (+ `PowerShell` en Windows) |
| Skills | disclosure / `/skill` (índice + cuerpo) | tool **`Skill`** (+ List/Search skills en cloud) |
| Extra típico | MCP inline o `.cursor/mcp.json` | `Agent` (subagentes), `AskUserQuestion`, Task* |

MCP **suma** tools (`mcp__server__tool`).  
Built-in = lo que el harness ya sabe hacer sin tu server.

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

<!-- _class: section-title -->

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

<!-- _class: section-title -->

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

<!-- _class: compact-table -->

# S09 · Full catalog (desde el turno 0)

Pregunta: “¿Cuánto son 25 USD en EUR?” · **2** llamadas al LLM.

| Paso | Quién | Texto que va al LLM | Qué pasa |
|------|-------|---------------------|----------|
| 1 | LLM | **messages:** system + user · **tools=:** 3 schemas (`convert_currency`, clima ×2) | pide `convert_currency(25, USD, EUR)` |
| 2 | Host | — | ejecuta FX |
| 3 | LLM | **messages:** + assistant tool_call + tool `{converted, rate}` · **tools=:** otra vez los 3 | responde en texto |

Cada llamada al LLM **re-paga** el catálogo completo.

---

<!-- _class: compact-table -->

# S09 · Deferred start

Misma pregunta · **4** llamadas al LLM · `tools=` dinámico.

| Paso | Quién | Texto que va al LLM | Qué pasa |
|------|-------|---------------------|----------|
| 1 | LLM | **messages:** system (“catálogo no cargado”) + user · **tools=:** solo `search_tools`, `bind_tools` | pide `search_tools("currency")` |
| 2 | Host | — | busca en el catálogo |
| 3 | LLM | **messages:** + matches `{name, desc corta}` · **tools=:** siguen las 2 meta | pide `bind_tools(["convert_currency"])` |
| 4 | Host | — | copia schema a `_bound` |
| 5 | LLM | **messages:** + `{bound:…}` · **tools=:** meta + schema de `convert_currency` | llama `convert_currency(…)` |
| 6 | Host | — | ejecuta FX |
| 7 | LLM | **messages:** + tool `{converted, rate}` · **tools=:** meta + `convert_currency` | responde en texto |

Más turnos, menos schemas por turno. Gana cuando el catálogo es grande.

---

# S09 · Demo (costo)

```text
full catalog     → caro desde el turno 0 (N schemas × cada LLM call)
deferred start   → barato al inicio (solo meta-tools)
after bind       → subset real en contexto
```

Con N chico el deferred puede salir más caro (turnos extra).  
Con N grande (p. ej. `inflate_catalog`) el full se hincha; el deferred casi no.

---

<!-- _class: section-title -->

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
from servers import convert_currency, get_current_temperature

fx = convert_currency(amount=10, from_currency="USD", to_currency="EUR")
print({"converted": fx.get("converted"), "rate": fx.get("rate")})
```

Stdout mínimo al modelo — sin reenviar el payload crudo completo.

---

<!-- _class: compact-table -->

# S10 · Prompt clásico (schemas en el LLM)

Misma tarea (FX + un dato de clima) · resultados **enteros** vuelven al transcript.

| Paso | Quién | Texto que va al LLM | Qué pasa |
|------|-------|---------------------|----------|
| 1 | LLM | **messages:** system + user · **tools=:** N schemas completos | pide `convert_currency(...)` (y/o clima) |
| 2 | Host | — | ejecuta tool(s); payload crudo completo |
| 3 | LLM | **messages:** + assistant tool_call(s) + tool `{…payload completo…}` · **tools=:** otra vez N | responde (o pide otra tool) |

Cada tool result grande **re-entra** al contexto del modelo.

---

<!-- _class: compact-table -->

# S10 · Code mode (`servers/` + exec)

El “bind” es **import** / leer archivos. Las tools se llaman **fuera** del prompt.

| Paso | Quién | Texto que va al LLM | Qué pasa |
|------|-------|---------------------|----------|
| 1 | LLM | **messages:** system + user · **tools=:** p. ej. `execute_code` / listar FS · **no** los N schemas | escribe Python (`from servers import …`) o explora `servers/` |
| 2 | Host | — | corre el código: `import` → `call_mcp_tool` → MCP/tools; captura **stdout** |
| 3 | LLM | **messages:** + stdout chico `{"converted":…,"rate":…}` (+ stderr si hubo) · **sin** payload crudo | responde en texto |

Las llamadas MCP ocurren en el runtime (paso 2). Al modelo solo vuelve lo que el código **imprimió**.

---

# S10 · Dos costos (Anthropic)

No es solo “muchas tools”. Hay **dos** maneras de hinchar el contexto:

1. **Definiciones** — N schemas en `tools=` desde el turno 0  
2. **Resultados intermedios** — el payload de una tool vuelve al LLM… y después el modelo lo **vuelve a escribir** como argumento de la siguiente

Deferred (S09) ataca sobre todo (1).  
Code mode (S10) ataca **(1) y (2)**.

---

# S10 · Ejemplo Drive → Salesforce

Pedido del usuario:

> “Bajá la transcripción de Drive y pegala en el lead de Salesforce.”

Dos tools en cadena:

```text
gdrive.getDocument(documentId)
        ↓  transcript largo
salesforce.updateRecord(..., Notes: transcript)
```

El dato tiene que ir de A → B. La pregunta es: **¿pasa por el contexto del modelo?**

---

# S10 · Sin code mode · el LLM es el cable

```text
1. LLM  →  gdrive.getDocument(...)
2. Host →  transcript completo  ──► entra al context window
3. LLM  →  salesforce.updateRecord(Notes: "<todo el transcript otra vez>")
4. Host →  escribe en Salesforce
```

El mismo texto atraviesa el modelo **dos veces**:

- como **tool result** (paso 2)  
- como **argumento** de la siguiente tool (paso 3)

Reunión de ~2 h ≈ **+50k tokens** de más. Y más chance de error al “copiar”.

---

# S10 · Con code mode · el dato no re-entra

El modelo escribe código; el runtime mueve el blob:

```python
transcript = (await gdrive.getDocument({ "documentId": "abc123" })).content
await salesforce.updateRecord({
    "objectType": "SalesMeeting",
    "recordId": "...",
    "data": { "Notes": transcript },
})
print("ok")  # lo único que vuelve al LLM
```

```text
Drive  ──transcript──►  variable en el runtime  ──►  Salesforce
                              ↑
                         el LLM no lo reescribe
```

Al contexto solo llega un stdout chico (`ok` / un resumen).

---

# S10 · ¿Qué es la “duplicación”?

No es que Drive guarde dos copias.

Es **duplicación en el context window**: el mismo resultado intermedio aparece

1. como salida de tool A, y  
2. otra vez como input de tool B  

…porque el modelo hace de **cable USB entre APIs**.

Code mode saca ese cable: el dato vive en una variable; el LLM **orquesta**, no retransmite payloads.

Mismo truco para filtrar: sheet de 10k filas → `filter` / `print` de 5 filas → el modelo solo ve 5.

---

# S10 · Costo (vs deferred)

| | Deferred (S09) | Code mode (S10) |
|--|----------------|-----------------|
| Disclosure | `search` → `bind` schema | FS / `import` |
| Filtrar / no duplicar results | débil (JSON entero al LLM) | fuerte (`print` / variables en runtime) |
| Llamadas LLM | más turnos meta | suele 2 (escribir código → leer stdout) |
| Riesgo | bajo | ejecutar código del modelo → sandbox real |

S09 baja schemas. S10 además evita que resultados grandes **re-entren** al prompt.

---

# S10 · Caso real: Claude Science (transcript)

Sesión *Reproduce Paper Figures 5C y 5F* (OPERON / `claude-opus-5`).

El harness **no** corrió en la nube: ejecutó tools **en la Mac local** vía `~/.claude-science/` (conda + workspace).

| | |
|--|--|
| Tool calls | **243** (15 tools distintas) |
| Duración / costo | ~11.4 h · ~US$31.58 |
| Env principal | **`fig5`** (creada en la sesión) |

Abajo: conteo de tools, paquetes del env y GB bajados a disco.

---

<!-- _class: compact-table -->

# S10 · Tools used (by count)

**243** llamadas · **15** tools

| Count | % | Tool |
|------:|----:|------|
| 109 | 44.9% | `bash` |
| 40 | 16.5% | `python` |
| 29 | 11.9% | `edit_file` |
| 19 | 7.8% | `wait_for_notification` |
| 13 | 5.3% | `update_step_status` |
| 8 | 3.3% | `repl` |
| 6 | 2.5% | `read_file` |
| 5 | 2.1% | `save_artifacts` |
| 4 | 1.6% | `write_memory` |
| 2 | 0.8% | `fetch_article_fulltext` |
| 2 | 0.8% | `skill` (`pdf-explore`, `figure-style`) |
| 2 | 0.8% | `manage_environments` |
| 2 | 0.8% | `manage_packages` |
| 1 | 0.4% | `list_compute` |
| 1 | 0.4% | `generate_plan` |

Dominan **bash + python**: el modelo orquesta; el runtime alinea FASTQ, hace tracks y plottea.

---

<!-- _class: compact-table -->

# S10 · Environment used · key packages

**Env:** `fig5` · `~/.claude-science/conda/envs/fig5` · Python **3.11.16** · **241** pkgs (~856 MB hoy)

Creada con `manage_environments` (conda-forge + bioconda). También se usó el env compartido `python` (exploración).

| Package | Version |
|---|---|
| python | 3.11.16 |
| bowtie2 | 2.5.5 |
| hisat2 | 2.2.3 |
| samtools | 1.24 |
| deeptools | 3.5.6 |
| pygenometracks | 3.3 |
| pybigwig | 0.3.25 |
| pysam | 0.24.1 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| numpy | 2.4.6 |
| requests | 2.34.2 |
| pigz | 2.8 |

---

# S10 · How much was downloaded

Datos bajados **a la máquina local** para armar las figuras:

| Data | Size |
|---|---|
| FASTQ (plan, 48 SRRs) | **~57 GB** |
| FASTQ observados mid-run | hasta **~37 GB** (44/48) |
| hg38 (`hg38.fa`) | **~2.9 GB** |
| GENCODE GTF | **~17 MB** |
| Peak calls | **~36 MB** |
| Caída de disco libre | **301 → 243 Gi ≈ 58 GB** |

**Estimación total:** ~**50–60 GB** descargados/escritos (FASTQ + genoma + intermedios).

El workspace del proyecto ya se limpió; queda sobre todo el env `fig5` (~0.86 GB) bajo `~/.claude-science`.

---

<!-- _class: section-title -->

# S11 — Blueprint del harness

### Notebook `11`

---

# S11 · Completitud sobre el loop (Guo)

Ya vimos el mapa al inicio. Acá **medimos** qué tan completo está nuestro harness base.


```text
Observation → Context → Model → Action → Verify → State → Loop
```

| Pieza | En la clase (hasta acá) |
|-------|-------------------------|
| Observation | delgada |
| Context | medio–fuerte (08–09) |
| Control loop | fuerte (02) |
| Action | fuerte (03–05, 10) |
| State | gap (stretch en 14) |
| Verification | gap → **S12** |

---

# S11 · Self-score Meng (demo)

Checklist `H = (E,T,C,S,L,V)` — ejemplo de harness **base débil**:

```text
E=.5  T=1.0  C=.8  S=.2  L=.2  V=.1
mean ≈ 0.47 / 1.00
```

Priorizar **L y V** (próximo notebook). **S** queda como gap explícito hasta stretch del capstone.

---

<!-- _class: section-title -->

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

<!-- _class: section-title -->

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
- Docker **no** es must del capstone (S14, **opcional**)

---

<!-- _class: section-title -->

# Bibliografía (referencias de la clase)

### Lecturas detrás del mapa Guo / Meng, MCP y harnesses

---

<!-- _class: compact-table -->

# Bibliografía · surveys y harness

| Ref | Publicación |
|-----|-------------|
| **Guo et al.** | *From Question Answering to Task Completion…* (arXiv:2606.20683) — 4 paradigmas + 6 responsabilidades; evidencia modelo×harness (p.ej. Terminal-Bench 2.0) |
| **Meng et al.** | *Agent Harness for Large Language Model Agents: A Survey* — checklist `H = (E,T,C,S,L,V)`; comportamiento = modelo–harness–entorno |
| **SWE-agent** | Yang et al. — ACI con modelo fijo: ~12.5% SWE-bench vs ~1.3% RAG (GPT-4 Turbo) |
| **Anthropic** | *Building effective agents* — workflows vs agents; routing / chaining / etc. |
| **Anthropic** | *Code execution with MCP* — tools como FS/código; no duplicar resultados en el contexto |
| **Anthropic** | *Writing effective tools for agents* — diseño de tools / ACI |

---

<!-- _class: compact-table -->

# Bibliografía · protocolo, productos y loop

| Ref | Publicación |
|-----|-------------|
| **MCP** | *Model Context Protocol* (spec + docs) — discovery / `tools/list` / `tools/call` |
| **LangGraph** | Documentación LangChain/LangGraph — `StateGraph`, control loop |
| **Cursor** | *Dynamic context discovery* + Agent Skills — progressive disclosure de skills |
| **Claude Code / Agent SDK** | Docs Anthropic (tools, skills, hooks, MCP) — harness de producto programable |
| **Yao et al.** | *ReAct* (2022) — Observation → Thought → Action (fondo del loop agent↔tools) |

Links en notebooks `07`, `10`, `11` y en el README de la carpeta.

---

<!-- _class: section-title -->

# S14 — Capstone: tu mini-harness (**opcional**)

### Notebook `14` · no es obligatorio para aprobar la clase

---

# S14 · Must (si lo entregás)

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

**Próximo paso:** notebooks 01–13 (y labs SDK).  
S14 / notebook `14` es **opcional** (ensayo de mini-harness). La próxima clase profundiza LangGraph.

---

# Mapa rápido notebooks ↔ slides

| Slides | Notebook |
|--------|----------|
| S01–S03 | `01`–`03` |
| S04–S05 | `04`–`05` MCP |
| S06–S07 | `06`–`07` host / producto |
| S08–S10 | `08`–`10` contexto / code |
| S11–S13 | `11`–`13` blueprint / V / sandbox |
| Bibliografía | refs Guo / Meng / Anthropic / MCP / … |
| S14 (**opcional**) | `14` capstone |

Corridas con LLM: notebooks locales / `.env` — el deck usa demos **congeladas**.

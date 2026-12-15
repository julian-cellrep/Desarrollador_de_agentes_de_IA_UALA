# Apunte — Clase 8c: product harness para el workflow de soporte

> Complemento de la clase 08 (LangGraph + HITL + MCP).  
> Prerrequisitos: 7a (workflow de tickets), 07c (host vs protocolo; product harnesses), 08 (grafo + `interrupt`).

## 1. La pregunta

En 7a el flujo de control vive en **nuestro código** (router + ramas).  
En 08 ese flujo se declara en **LangGraph** y gana persistencia e interrupciones.  

¿Se puede “resolver lo mismo” con un harness de producto (acá: **Claude Agent SDK**)?

**Respuesta corta:** se puede **aproximar** el *comportamiento visible* (consultar docs/tickets, abrir ticket, pedir escalar), pero **no** se obtiene el mismo *objeto de ingeniería* (FSM + estado durable + HITL por `thread_id`).

## 2. Tres piezas del harness de producto

| Pieza | Rol en 08c | Equivalente aproximado en 08 |
|-------|------------|------------------------------|
| **MCP tools** | Action: docs toy + tickets | Tools / MCP read-only + nodos de escritura |
| **Skill** (`soporte-tickets`) | Procedimiento de routing en lenguaje natural | Aristas + prompts de nodos |
| **Hooks** (`.claude/settings.json` → `PreToolUse`) | Política: denegar `crear_ticket` / `escalar_ticket` al agente | `interrupt` + nodos `aprobar` / `escalar` |

El modelo **nunca** “instala” MCP ni skills: el host inyecta schemas e instrucciones.  
`CLAUDE.md` es el contexto fijo del project; el skill es el procedimiento on-demand.

## 3. Lo que se gana

1. **Velocidad de prototipo** si el equipo ya vive en Claude Code / Agent SDK.  
2. **ACI rica** del producto (permisos, skills, hooks).  
3. **Misma Action estándar (MCP)** que en 08: el server puede reusar `tickets_db`.  
4. **Política de escritura en el host** (hook), alineado con “la defensa vive en el host” (08 §6.8).

## 4. Lo que se pierde (salvedades)

1. **Garantía de camino:** el skill no es una arista. El modelo puede saltearse pasos, abrir tickets de más, o intentar escalar.  
2. **Estado explícito:** no hay `EstadoSoporte` tipado ni historial de checkpoints por super-step; el “estado” es el transcript.  
3. **HITL durable de LangGraph:** `interrupt` + reanudar horas después con el mismo `thread_id` y re-ejecución controlada del nodo. Un hook `deny` es otra mecánica (falla la tool ahora; no deja un payload `__interrupt__` reanudable igual).  
4. **Enumerabilidad / pass^k de caminos:** en 7a/08 podés listar trayectorias; acá evaluás trazas de agente.  
5. **Mínimo privilegio por ruta:** en LangGraph cada nodo ve un `toolConfig` distinto; en el producto el catálogo MCP suele estar más “todo visible” salvo que el host filtre.  
6. **RAG real del TP:** acá el corpus es **toy**. El MDN + embeddings siguen siendo responsabilidad del pipeline de clases 3–6 / grafo 08.

## 5. Mapa mental

```text
                    ┌── LangGraph (08) ── FSM + checkpointer + interrupt
workflow 7a ────────┤
                    └── Product harness (08c) ── skill + MCP + hooks
                         (agente restringido, no FSM)
```

Regla práctica del curso: **harness de producto para explorar**; **grafo propio cuando el control, la auditoría y el HITL durable son el requisito**.

## 6. Lecturas

- Anthropic — *Building effective agents* (workflow vs agent).  
- Clase 07c — host vs protocolo; skills vs tools.  
- Clase 08 — apunte §1 (FSM), §5 (`interrupt`), §6 (MCP + seguridad).

"""Chat Streamlit — LangGraph HITL (clase 08).

Muestra lo que el notebook enseña en vivo:
- camino de nodos (auditoría)
- EstadoSoporte
- interrupt / Command(resume) para escalar
- thread_id + checkpoints SQLite

Uso (desde esta carpeta, con AWS/Bedrock configurados):

    streamlit run chat_app.py
"""
from __future__ import annotations

import uuid
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
# Antes de importar grafo_soporte / boto3: hace falta AWS_BEARER_TOKEN_BEDROCK.
load_dotenv(HERE / ".env")
load_dotenv(HERE.parent / ".env")

import streamlit as st
from langgraph.types import Command

import tickets_db as tdb
from grafo_soporte import (
    ensure_tickets_db,
    estado_publico,
    interrupt_payload,
    make_checkpointer,
    construir_grafo,
)

st.set_page_config(page_title="Clase 08 — LangGraph HITL", page_icon="🔀", layout="wide")


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
    if "usuario" not in st.session_state:
        st.session_state.usuario = "ana"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "last_state" not in st.session_state:
        st.session_state.last_state = None
    if "last_path" not in st.session_state:
        st.session_state.last_path = []
    if "db_ready" not in st.session_state:
        ensure_tickets_db(reiniciar=False)
        st.session_state.db_ready = True


@st.cache_resource
def get_grafo():
    ensure_tickets_db(reiniciar=False)
    checkpointer, _ = make_checkpointer()
    return construir_grafo(checkpointer)


def config_hilo() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _camino_turno(auditoria: list[dict] | None, desde_resume: bool) -> list[str]:
    """Camino del último tramo: desde el último clasificar, o nodos post-HITL al reanudar."""
    if not auditoria:
        return []
    nodos = [e.get("nodo", "?") for e in auditoria]
    if desde_resume:
        # Tras Command(resume): aprobar (+ escalar | informar_rechazo)
        for i in range(len(nodos) - 1, -1, -1):
            if nodos[i] == "aprobar":
                return nodos[i:]
        return nodos[-2:] if len(nodos) >= 2 else nodos
    # Turno nuevo: desde el último clasificar
    for i in range(len(nodos) - 1, -1, -1):
        if nodos[i] == "clasificar":
            return nodos[i:]
    return nodos


def aplicar_resultado(result: dict, *, desde_resume: bool = False) -> None:
    payload = interrupt_payload(result)
    grafo = get_grafo()
    snap = grafo.get_state(config_hilo())
    values = dict(snap.values) if snap and snap.values else {
        k: v for k, v in (result or {}).items() if k != "__interrupt__"
    }
    st.session_state.last_state = estado_publico(values)
    path = _camino_turno(values.get("auditoria"), desde_resume=desde_resume)
    if payload and (not path or path[-1] != "aprobar"):
        path = path + ["aprobar ⏸"]
    st.session_state.last_path = path
    if payload:
        st.session_state.pending_interrupt = payload
        return
    st.session_state.pending_interrupt = None
    respuesta = values.get("respuesta") or "(sin respuesta)"
    st.session_state.messages.append({"role": "assistant", "content": respuesta})


def correr_turno(consulta: str) -> None:
    grafo = get_grafo()
    st.session_state.messages.append({"role": "user", "content": consulta})
    # El host posee el diálogo: cada loop recibe el historial completo.
    # (El checkpointer guarda EstadoSoporte del grafo, no sustituye esto.)
    historial = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    with st.spinner("Ejecutando grafo…"):
        result = grafo.invoke(
            {
                "consulta": consulta,
                "usuario": st.session_state.usuario,
                "historial": historial,
            },
            config_hilo(),
        )
    aplicar_resultado(result, desde_resume=False)


def reanudar(decision: dict) -> None:
    grafo = get_grafo()
    with st.spinner("Reanudando con Command(resume)…"):
        result = grafo.invoke(Command(resume=decision), config_hilo())
    aplicar_resultado(result, desde_resume=True)


# --- UI ----------------------------------------------------------------------
_init_session()
grafo = get_grafo()

with st.sidebar:
    st.header("Sesión LangGraph")
    st.caption("Un `thread_id` = un hilo con checkpoints en SQLite.")
    st.session_state.usuario = st.text_input("Usuario", value=st.session_state.usuario)
    st.text_input("thread_id", value=st.session_state.thread_id, disabled=True)
    c1, c2 = st.columns(2)
    if c1.button("Nuevo hilo", use_container_width=True):
        st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_interrupt = None
        st.session_state.last_state = None
        st.session_state.last_path = []
        st.rerun()
    if c2.button("Reiniciar tickets", use_container_width=True):
        ensure_tickets_db(reiniciar=True)
        st.toast("tickets_clase10.db reiniciada")
    st.divider()
    st.subheader("Tickets del usuario")
    try:
        tickets = tdb.listar_tickets(st.session_state.usuario)
        if tickets:
            for t in tickets:
                st.markdown(
                    f"**#{t['id']}** · `{t['estado']}`  \n"
                    f"{t['pregunta'][:80]}{'…' if len(t['pregunta']) > 80 else ''}"
                )
        else:
            st.caption("Sin tickets aún.")
    except Exception as e:
        st.caption(f"No pude listar tickets: {e}")
    st.divider()
    st.markdown(
        """
**Probá**
1. *¿Qué es la Converse API?* → recuperar → generar
2. *¿Cómo está mi ticket #1?* → consultar
3. *Lo quiero escalar, hace mucho* → el historial aporta el #1 → interrupt
"""
    )

st.title("Clase 08 — Chat con grafo LangGraph")
st.caption(
    "El camino, el estado y el `interrupt` son el producto pedagógico. "
    "El chat es el host: en cada turno pasa `historial` completo al grafo "
    "para que el modelo vea lo charlado en loops anteriores."
)

# Mensajes
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# HITL pendiente
pending = st.session_state.pending_interrupt
if pending:
    st.warning("El grafo está **pausado** en `nodo_aprobar` (`interrupt`). Decí cómo continuar.")
    with st.expander("Payload del interrupt", expanded=True):
        st.json(pending)
    args = pending.get("argumentos") or {}
    motivo_default = args.get("motivo", "")
    with st.form("hitl_form"):
        accion = st.radio(
            "Decisión",
            ["aprobar", "editar", "rechazar"],
            horizontal=True,
            help="Se envía con Command(resume=…)",
        )
        motivo_edit = st.text_area("Nuevo motivo (si editás)", value=motivo_default, height=80)
        razon = st.text_input("Razón del rechazo (si rechazás)", value="")
        if st.form_submit_button("Reanudar grafo", type="primary"):
            if accion == "aprobar":
                decision = {"accion": "aprobar"}
            elif accion == "editar":
                decision = {"accion": "editar", "motivo": motivo_edit.strip()}
            else:
                decision = {
                    "accion": "rechazar",
                    "razon": razon.strip() or "rechazado desde el chat",
                }
            reanudar(decision)
            st.rerun()

# Input (deshabilitado mientras hay interrupt)
prompt = st.chat_input(
    "Escribí una consulta…",
    disabled=bool(pending),
)
if prompt and not pending:
    correr_turno(prompt.strip())
    st.rerun()

# Panel de introspección
st.divider()
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Camino (auditoría)")
    path = st.session_state.last_path
    if path:
        st.code(" → ".join(path), language=None)
        aud = (st.session_state.last_state or {}).get("auditoria") or []
        st.json(aud)
    else:
        st.caption("Todavía no hubo un turno en este hilo.")
with col_b:
    st.subheader("EstadoSoporte")
    if st.session_state.last_state:
        vista = dict(st.session_state.last_state)
        # respuesta ya está en el chat; la dejamos pero compacta
        st.json(vista)
    else:
        st.caption("Sin estado aún.")

# Snapshot crudo (útil para enseñar checkpoints)
with st.expander("Snapshot LangGraph (`get_state`)"):
    try:
        snap = grafo.get_state(config_hilo())
        st.write(
            {
                "thread_id": st.session_state.thread_id,
                "next": list(snap.next) if snap else [],
                "tasks": [getattr(t, "name", str(t)) for t in (snap.tasks or [])] if snap else [],
            }
        )
        if snap and snap.values:
            st.json(
                {
                    k: snap.values.get(k)
                    for k in (
                        "intencion",
                        "propuesta",
                        "decision",
                        "error",
                        "ticket_id",
                        "respuesta",
                    )
                    if k in snap.values
                }
            )
    except Exception as e:
        st.caption(f"Sin snapshot: {e}")

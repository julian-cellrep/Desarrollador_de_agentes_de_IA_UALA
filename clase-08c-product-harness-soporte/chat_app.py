"""Chat Streamlit — soporte_lab con Claude Agent SDK (clase 08c).

Credenciales: `.env` en esta carpeta (ver `.env.example`).

  streamlit run chat_app.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "soporte_lab"
SERVER = ROOT / "mcp_soporte" / "servidor_soporte_mcp.py"
CLASE08 = ROOT.parent / "clase-08-langgraph-hitl-mcp"
DB_PATH = LAB / "tickets_08c.db"
HOOK_LOG = LAB / "hooks_mcp.log"

load_dotenv(ROOT / ".env", override=False)

st.set_page_config(page_title="08c — Soporte (Claude)", page_icon="🎫", layout="centered")


def _mcp_env(usuario: str) -> dict[str, str]:
    return {
        "TICKETS_USUARIO": usuario,
        "TICKETS_DB": str(DB_PATH),
        "PYTHONPATH": os.pathsep.join([str(CLASE08), str(ROOT / "mcp_soporte")]),
        "ALLOW_ESCALAR": os.environ.get("ALLOW_ESCALAR", "0"),
    }


def ensure_db() -> None:
    if str(CLASE08) not in sys.path:
        sys.path.insert(0, str(CLASE08))
    import tickets_db

    tickets_db.DB_PATH = str(DB_PATH)
    os.environ["TICKETS_DB"] = str(DB_PATH)
    if not DB_PATH.exists():
        tickets_db.reiniciar_base()


def reiniciar_tickets() -> list:
    if str(CLASE08) not in sys.path:
        sys.path.insert(0, str(CLASE08))
    import tickets_db

    tickets_db.DB_PATH = str(DB_PATH)
    os.environ["TICKETS_DB"] = str(DB_PATH)
    tickets_db.reiniciar_base()
    return tickets_db.listar_tickets(st.session_state.get("usuario", "ana"))


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.claude_session_id = None
    st.session_state.pending_crear = None
    st.session_state.pending_escalar = None


def _parse_jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _unwrap_tool_result(result: Any) -> Any:
    """Best-effort: MCP often wraps JSON in content[].text."""
    data = _parse_jsonish(result)
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and "text" in first:
            return _parse_jsonish(first.get("text"))
        return data
    if isinstance(data, dict) and "content" in data:
        return _unwrap_tool_result(data.get("content"))
    return data


def _tool_payload(tool: dict[str, Any], fallback_keys: tuple[str, ...]) -> dict[str, Any] | None:
    payload = _unwrap_tool_result(tool.get("result"))
    if isinstance(payload, dict):
        return payload
    inp = tool.get("input")
    if isinstance(inp, dict) and any(inp.get(k) not in (None, "") for k in fallback_keys):
        return {"ok": True, **inp}
    return None


def extract_crear_proposal(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Si el agente llamó proponer_crear_ticket con ok, devolvemos el payload para la UI."""
    for tool in tools or []:
        name = str(tool.get("name") or "")
        if "proponer_crear_ticket" not in name:
            continue
        payload = _tool_payload(tool, ("pregunta",))
        if not isinstance(payload, dict) or payload.get("ok") is False:
            continue
        pregunta = " ".join(str(payload.get("pregunta") or "").split())
        if not pregunta:
            continue
        return {
            "pregunta": pregunta,
            "contexto_recuperado": str(payload.get("contexto_recuperado") or ""),
            "usuario": st.session_state.get("usuario", "ana"),
        }
    return None


def extract_escalar_proposal(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Si el agente llamó proponer_escalamiento con ok, devolvemos el payload para la UI."""
    for tool in tools or []:
        name = str(tool.get("name") or "")
        if "proponer_escalamiento" not in name:
            continue
        payload = _tool_payload(tool, ("ticket_id", "motivo"))
        if not isinstance(payload, dict) or payload.get("ok") is False:
            continue
        try:
            ticket_id = int(payload.get("ticket_id"))
        except (TypeError, ValueError):
            continue
        motivo = " ".join(str(payload.get("motivo") or "").split())
        if ticket_id < 1 or not motivo:
            continue
        return {
            "ticket_id": ticket_id,
            "motivo": motivo,
            "usuario": str(payload.get("usuario") or st.session_state.get("usuario", "ana")),
            "estado_actual": payload.get("estado_actual"),
        }
    return None


def _tickets_db():
    if str(CLASE08) not in sys.path:
        sys.path.insert(0, str(CLASE08))
    import tickets_db

    tickets_db.DB_PATH = str(DB_PATH)
    os.environ["TICKETS_DB"] = str(DB_PATH)
    return tickets_db


def crear_ticket_desde_host(pregunta: str, contexto_recuperado: str, usuario: str) -> int:
    """Escritura en la DB desde Streamlit (no vía MCP del agente)."""
    tickets_db = _tickets_db()
    normalizada = " ".join(pregunta.lower().split())
    clave = tickets_db.clave_idempotencia(usuario, normalizada, "crear_ticket")
    return tickets_db.crear_ticket(usuario, pregunta, contexto_recuperado, clave)


def escalar_ticket_desde_host(ticket_id: int, motivo: str, usuario: str) -> dict[str, Any]:
    """Escritura de escalamiento desde Streamlit (no vía MCP del agente)."""
    tickets_db = _tickets_db()
    clave = tickets_db.clave_idempotencia(usuario, ticket_id, motivo, "escalar")
    return tickets_db.escalar_ticket(ticket_id, usuario, motivo, clave)

def _truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def claude_auth_ok() -> bool:
    """Anthropic API key **o** Bedrock (`CLAUDE_CODE_USE_BEDROCK` + región + ~/.aws)."""
    if (os.environ.get("ANTHROPIC_API_KEY") or "").strip():
        return True
    if not _truthy("CLAUDE_CODE_USE_BEDROCK"):
        return False
    return bool(
        (os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "").strip()
    )


def claude_auth_label() -> str:
    if _truthy("CLAUDE_CODE_USE_BEDROCK"):
        region = (
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "?"
        ).strip()
        return f"Bedrock ({region})"
    if (os.environ.get("ANTHROPIC_API_KEY") or "").strip():
        return "ANTHROPIC_API_KEY"
    return "sin auth"


def _claude_sdk_env() -> dict[str, str]:
    """Vars que el subprocess de Claude Code necesita (API key o Bedrock + AWS)."""
    env: dict[str, str] = {
        "ALLOW_ESCALAR": os.environ.get("ALLOW_ESCALAR", "0"),
    }
    for key in (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION",
    ):
        val = (os.environ.get(key) or "").strip()
        if val:
            env[key] = val
    return env


def _short_json(value: Any, limit: int = 4000) -> Any:
    """Recorta payloads grandes para el expander."""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        text = str(value)
    if len(text) <= limit:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text[:limit] + f"… (+{len(text) - limit} chars)"


def render_tool_calls(tools: list[dict[str, Any]] | None) -> None:
    if not tools:
        return
    with st.expander(f"Tool calls ({len(tools)})", expanded=False):
        for i, tool in enumerate(tools, 1):
            st.markdown(f"**{i}. `{tool.get('name', 'tool')}`**")
            payload = {"input": tool.get("input")}
            if tool.get("result") is not None:
                payload["result"] = tool.get("result")
            st.json(payload)


async def _claude_once(
    prompt: str,
    usuario: str,
    session_id: str | None,
    *,
    use_claude_md: bool = True,
    use_skill: bool = True,
) -> tuple[str, str | None, list[dict[str, Any]]]:
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
        query,
    )

    if not claude_auth_ok():
        raise RuntimeError(
            "Claude: configurá ANTHROPIC_API_KEY, o bien "
            "CLAUDE_CODE_USE_BEDROCK=1 + AWS_REGION (y credenciales en ~/.aws)."
        )

    # CLAUDE.md off → setting_sources=[] (también sin hooks del project).
    # Skill off → skills=[] (MCP sigue igual).
    opts: dict = {
        "cwd": str(LAB),
        "setting_sources": ["project"] if use_claude_md else [],
        "skills": ["soporte-tickets"] if use_skill else [],
        "mcp_servers": {
            "soporte": {
                "command": sys.executable,
                "args": [str(SERVER)],
                "env": _mcp_env(usuario),
            }
        },
        # "mcp_servers": {
        #     "soporte": {
        #         "type": "http",
        #         "url": "https://127.0.0.1:8765/mcp",
        #     }
        # }
        "allowed_tools": ["mcp__soporte__*"],
        "env": _claude_sdk_env(),
    }
    if session_id:
        opts["resume"] = session_id

    options = ClaudeAgentOptions(**opts)
    chunks: list[str] = []
    new_sid = session_id
    final = None
    tools: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text:
                    chunks.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    entry = {
                        "id": block.id,
                        "name": block.name,
                        "input": _short_json(block.input),
                        "result": None,
                    }
                    by_id[block.id] = entry
                    tools.append(entry)
        elif isinstance(message, UserMessage):
            content = message.content
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, ToolResultBlock):
                        entry = by_id.get(block.tool_use_id)
                        if entry is not None:
                            entry["result"] = _short_json(block.content)
                            if block.is_error:
                                entry["error"] = True
            if getattr(message, "tool_use_result", None) and message.parent_tool_use_id:
                entry = by_id.get(message.parent_tool_use_id)
                if entry is not None and entry.get("result") is None:
                    entry["result"] = _short_json(message.tool_use_result)
        elif isinstance(message, ResultMessage):
            new_sid = message.session_id or new_sid
            if message.result:
                final = message.result
            if getattr(message, "is_error", False):
                errs = getattr(message, "errors", None) or [message.subtype]
                raise RuntimeError("; ".join(str(e) for e in errs))

    text = (final or "".join(chunks)).strip() or "(sin texto)"
    return text, new_sid, tools


def run_claude(
    prompt: str,
    usuario: str,
    *,
    use_claude_md: bool = True,
    use_skill: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    text, sid, tools = asyncio.run(
        _claude_once(
            prompt,
            usuario,
            st.session_state.get("claude_session_id"),
            use_claude_md=use_claude_md,
            use_skill=use_skill,
        )
    )
    st.session_state.claude_session_id = sid
    return text, tools


# --- UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "claude_session_id" not in st.session_state:
    st.session_state.claude_session_id = None
if "usuario" not in st.session_state:
    st.session_state.usuario = (os.environ.get("TICKETS_USUARIO") or "ana").strip() or "ana"
if "use_claude_md" not in st.session_state:
    st.session_state.use_claude_md = True
if "use_skill" not in st.session_state:
    st.session_state.use_skill = True
if "pending_crear" not in st.session_state:
    st.session_state.pending_crear = None
if "pending_escalar" not in st.session_state:
    st.session_state.pending_escalar = None

ensure_db()

st.title("Soporte — Claude Agent SDK (08c)")
st.caption(
    "MCP + skill + hooks. Crear / escalar: el agente propone; Streamlit confirma y escribe en la DB."
)

# Escrituras sensibles: denegadas al agente; la UI confirma y escribe.
os.environ["ALLOW_CREAR"] = "0"
os.environ["ALLOW_ESCALAR"] = "0"

with st.sidebar:
    st.header("Config")

    usuario = st.text_input("TICKETS_USUARIO", value=st.session_state.usuario)
    if usuario != st.session_state.usuario:
        st.session_state.usuario = usuario
        reset_conversation()

    st.subheader("Instrucciones")
    use_claude_md = st.toggle(
        "CLAUDE.md (+ hooks)",
        value=st.session_state.use_claude_md,
        help="Off → setting_sources=[]: sin CLAUDE.md ni hooks del project.",
    )
    use_skill = st.toggle(
        "Skill soporte-tickets",
        value=st.session_state.use_skill,
        help="Off → skills=[]. El MCP sigue disponible.",
    )
    if use_claude_md != st.session_state.use_claude_md or use_skill != st.session_state.use_skill:
        st.session_state.use_claude_md = use_claude_md
        st.session_state.use_skill = use_skill
        reset_conversation()
    if not use_claude_md:
        st.caption("Sin project: no corre el gate PreToolUse del lab.")
    if use_skill and not use_claude_md:
        st.caption(
            "Skill on sin CLAUDE.md: puede no descubrirse (vive bajo `.claude/`)."
        )
    if not use_claude_md and not use_skill:
        st.caption(
            "Sin CLAUDE.md ni skill: el MCP sigue conectado "
            "(nombres via ToolSearch). El modelo puede listar esas tools igual."
        )

    claude_ok = claude_auth_ok()
    st.markdown(f"- Auth: {'✅' if claude_ok else '❌'} {claude_auth_label()}")
    st.caption(f"cwd del agente: `{LAB.name}/`")

    if st.button("Nueva conversación"):
        reset_conversation()
        st.rerun()

    if st.button("Reiniciar tickets DB"):
        tickets = reiniciar_tickets()
        st.success(f"DB ok — {len(tickets)} ticket(s) para {st.session_state.usuario}")

    if HOOK_LOG.exists():
        with st.expander("hooks_mcp.log (últimas líneas)"):
            lines = HOOK_LOG.read_text(encoding="utf-8").splitlines()[-12:]
            st.code("\n".join(lines) or "(vacío)", language="json")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_tool_calls(msg.get("tools"))

pending = st.session_state.get("pending_crear")
if pending:
    with st.container(border=True):
        st.subheader("Confirmar creación de ticket")
        st.markdown(f"**Usuario:** `{pending['usuario']}`")
        st.markdown(f"**Pregunta:** {pending['pregunta']}")
        if pending.get("contexto_recuperado"):
            with st.expander("Contexto recuperado"):
                st.write(pending["contexto_recuperado"])
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Sí, crear ticket", type="primary", use_container_width=True):
                try:
                    ticket_id = crear_ticket_desde_host(
                        pending["pregunta"],
                        pending.get("contexto_recuperado") or "",
                        pending["usuario"],
                    )
                    st.session_state.pending_crear = None
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Ticket **#{ticket_id}** creado desde Streamlit "
                                f"(host → `tickets_db`, sin MCP del agente)."
                            ),
                            "tools": [],
                        }
                    )
                except Exception as exc:
                    st.error(f"No se pudo crear: {exc}")
                else:
                    st.rerun()
        with c2:
            if st.button("Cancelar creación", use_container_width=True):
                st.session_state.pending_crear = None
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "Creación de ticket cancelada por el humano.",
                        "tools": [],
                    }
                )
                st.rerun()

pending_esc = st.session_state.get("pending_escalar")
if pending_esc:
    with st.container(border=True):
        st.subheader("Confirmar escalamiento")
        st.markdown(f"**Ticket:** `#{pending_esc['ticket_id']}` · usuario `{pending_esc['usuario']}`")
        if pending_esc.get("estado_actual"):
            st.markdown(f"**Estado actual:** `{pending_esc['estado_actual']}`")
        st.markdown(f"**Motivo:** {pending_esc['motivo']}")
        e1, e2 = st.columns(2)
        with e1:
            if st.button("Sí, escalar", type="primary", use_container_width=True):
                try:
                    result = escalar_ticket_desde_host(
                        pending_esc["ticket_id"],
                        pending_esc["motivo"],
                        pending_esc["usuario"],
                    )
                    st.session_state.pending_escalar = None
                    repetida = " (idempotente, ya estaba aplicado)" if result.get("repetida") else ""
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Ticket **#{result.get('ticket_id')}** escalado desde Streamlit "
                                f"(estado `{result.get('estado')}`){repetida}."
                            ),
                            "tools": [],
                        }
                    )
                except Exception as exc:
                    st.error(f"No se pudo escalar: {exc}")
                else:
                    st.rerun()
        with e2:
            if st.button("Cancelar escalamiento", use_container_width=True):
                st.session_state.pending_escalar = None
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "Escalamiento cancelado por el humano.",
                        "tools": [],
                    }
                )
                st.rerun()

prompt = st.chat_input("Preguntá por docs o tickets…")
if prompt:
    st.session_state.pending_crear = None
    st.session_state.pending_escalar = None
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    tools: list[dict[str, Any]] = []
    with st.chat_message("assistant"):
        with st.spinner("Consultando Claude…"):
            try:
                reply, tools = run_claude(
                    prompt,
                    st.session_state.usuario,
                    use_claude_md=st.session_state.use_claude_md,
                    use_skill=st.session_state.use_skill,
                )
            except Exception as exc:
                reply = f"**Error:** {exc}"
                tools = []
        st.markdown(reply)
        render_tool_calls(tools)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "tools": tools}
    )
    crear = extract_crear_proposal(tools)
    if crear:
        st.session_state.pending_crear = crear
    escalar = extract_escalar_proposal(tools)
    if escalar:
        st.session_state.pending_escalar = escalar
    st.rerun()

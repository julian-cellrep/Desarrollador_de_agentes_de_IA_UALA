"""Servidor MCP de soporte (docs + tickets).

    TICKETS_USUARIO=ana TICKETS_DB=./tickets_08c.db python mcp_soporte/servidor_soporte_mcp.py

TICKETS_USUARIO lo fija el host. La política sobre escalar_ticket la aplica el host (hooks).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASE08C = HERE.parent
CLASE08 = CLASE08C.parent / "clase-08-langgraph-hitl-mcp"
sys.path.insert(0, str(CLASE08))
sys.path.insert(0, str(HERE))

import tickets_db  # noqa: E402
from corpus_juguete import buscar  # noqa: E402
from mcp.server import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

USUARIO = os.environ.get("TICKETS_USUARIO")
if not USUARIO:
    raise SystemExit("Falta TICKETS_USUARIO (la define el host al lanzar el servidor)")

# Base propia del lab 08c (no pisar la demo de clase-08).
os.environ.setdefault(
    "TICKETS_DB",
    str(CLASE08C / "soporte_lab" / "tickets_08c.db"),
)

mcp = MCPServer(
    "soporte-curso",
    instructions=(
        "Soporte: documentación y tickets del usuario actual. "
        "Para abrir ticket: proponer_crear_ticket (el host confirma y crea). "
        "Para escalar: proponer_escalamiento; escalar_ticket solo si el host lo autoriza."
    ),
)

SOLO_LECTURA = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
ESCRITURA = ToolAnnotations(readOnlyHint=False, idempotentHint=True, openWorldHint=False)


@mcp.tool(annotations=SOLO_LECTURA)
def buscar_documentacion(consulta: str) -> dict:
    """Busca evidencia documental. Devuelve chunks; lista vacía = sin evidencia suficiente."""
    chunks = buscar(consulta)
    return {"encontrados": len(chunks), "chunks": chunks}


@mcp.tool(annotations=SOLO_LECTURA)
def consultar_estado_ticket(ticket_id: int) -> dict:
    """Consulta UN ticket del usuario actual por número. No inventes IDs."""
    if ticket_id < 1:
        raise ValueError("ticket_id debe ser >= 1")
    return tickets_db.consultar_estado_ticket(ticket_id, USUARIO)


@mcp.tool(annotations=SOLO_LECTURA)
def listar_mis_tickets() -> list[dict]:
    """Lista tickets del usuario actual (id, estado, pregunta)."""
    return tickets_db.listar_tickets(USUARIO)


@mcp.tool(annotations=SOLO_LECTURA)
def proponer_crear_ticket(pregunta: str, contexto_recuperado: str = "") -> dict:
    """Arma una propuesta de ticket nuevo sin guardarlo. El host (UI) confirma y crea."""
    pregunta = " ".join((pregunta or "").split())
    if not pregunta:
        return {"ok": False, "error": "pregunta vacía"}
    return {
        "ok": True,
        "accion": "crear_ticket",
        "usuario": USUARIO,
        "pregunta": pregunta,
        "contexto_recuperado": contexto_recuperado or "",
        "efecto": "el host puede abrir un ticket 'abierto' tras confirmación humana",
    }


@mcp.tool(annotations=ESCRITURA)
def crear_ticket(pregunta: str, contexto_recuperado: str = "") -> dict:
    """Abre un ticket. En 08c el chat Streamlit lo niega por hook: la creación la hace el host.

    Idempotente por (usuario, pregunta). No uses esto desde el agente; usá proponer_crear_ticket.
    """
    normalizada = " ".join(pregunta.lower().split())
    clave = tickets_db.clave_idempotencia(USUARIO, normalizada, "crear_ticket")
    ticket_id = tickets_db.crear_ticket(USUARIO, pregunta, contexto_recuperado, clave)
    return {"ticket_id": ticket_id, "estado": "abierto", "usuario": USUARIO}


@mcp.tool(annotations=SOLO_LECTURA)
def proponer_escalamiento(ticket_id: int, motivo: str) -> dict:
    """Arma una propuesta de escalamiento sin ejecutarla. El ticket debe existir, ser del usuario y estar abierto."""
    info = tickets_db.consultar_estado_ticket(ticket_id, USUARIO)
    if not info.get("encontrado"):
        return {"ok": False, "error": "ticket inexistente o ajeno", "ticket_id": ticket_id}
    if info.get("estado") != "abierto":
        return {
            "ok": False,
            "error": f"ticket no abierto (estado={info.get('estado')})",
            "ticket_id": ticket_id,
        }
    return {
        "ok": True,
        "accion": "escalar_ticket",
        "ticket_id": ticket_id,
        "usuario": USUARIO,
        "motivo": motivo,
        "estado_actual": info["estado"],
        "efecto": "pasará a estado 'escalado'",
    }


@mcp.tool(annotations=ESCRITURA)
def escalar_ticket(ticket_id: int, motivo: str) -> dict:
    """Ejecuta el escalamiento. Re-valida estado al momento e idempotencia por clave."""
    clave = tickets_db.clave_idempotencia(USUARIO, ticket_id, motivo, "escalar")
    return tickets_db.escalar_ticket(ticket_id, USUARIO, motivo, clave)


if __name__ == "__main__":
    # Semilla reproducible la primera vez que aparece la DB del lab.
    db = Path(os.environ["TICKETS_DB"])
    if not db.exists():
        tickets_db.DB_PATH = str(db)
        tickets_db.reiniciar_base()
    mcp.run("stdio")

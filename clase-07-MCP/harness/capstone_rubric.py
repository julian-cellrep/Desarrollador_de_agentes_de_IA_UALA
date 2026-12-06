"""Rubrica del capstone (notebook 13): must / stretch / scoring."""

from __future__ import annotations

from typing import Any

MUST_HAVE = [
    {
        "id": "control_loop",
        "label": "Control loop LangGraph (agent_graph + max_steps)",
    },
    {
        "id": "action",
        "label": "Action: tools de la clase (TOOL_IMPL / registry; MCP opcional)",
    },
    {
        "id": "context_policy",
        "label": "Context policy: allowlist/filtro O deferred search→bind",
    },
    {
        "id": "verification",
        "label": "Verification: al menos 2 hooks (deny / assert / retry / budget)",
    },
    {
        "id": "self_score",
        "label": "Self-score E,T,C,S,L,V + mapa Guo; mean≥0.6 y L,V≥0.5",
    },
]

STRETCH = [
    {"id": "durable_state", "label": "Estado durable (checkpoint JSON del transcript)"},
    {"id": "mcp", "label": "Action vía MCP (stdio o HTTP) en lugar de TOOL_IMPL"},
    {"id": "human_approve", "label": "Human-approve stub en before_tool"},
]

OUT_OF_SCOPE = [
    "Meta-Harness / búsqueda automática de harness",
    "Frameworks multi-agente (CrewAI, AutoGen, …)",
    "Sandbox de producción / Docker obligatorio para aprobar",
    "Taxonomía completa de surveys (22 sistemas)",
]

GUO_SIX = [
    "observation",
    "context",
    "control_loop",
    "action",
    "state",
    "verification",
]

MENG_ETCSLV = [
    "E_execution",
    "T_tools",
    "C_context",
    "S_state",
    "L_lifecycle",
    "V_verification",
]


def score_harness(
    scores: dict[str, float],
    *,
    mean_min: float = 0.6,
    lv_min: float = 0.5,
) -> dict[str, Any]:
    """Evalúa checklist Meng-style. scores: keys en MENG_ETCSLV, valores 0..1."""
    missing = [k for k in MENG_ETCSLV if k not in scores]
    if missing:
        raise KeyError(f"Faltan claves de scoring: {missing}")
    vals = {k: float(scores[k]) for k in MENG_ETCSLV}
    for k, v in vals.items():
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{k}={v} fuera de [0, 1]")
    mean = sum(vals.values()) / len(vals)
    l_ok = vals["L_lifecycle"] >= lv_min
    v_ok = vals["V_verification"] >= lv_min
    passed = mean >= mean_min and l_ok and v_ok
    return {
        "scores": vals,
        "mean": round(mean, 3),
        "mean_min": mean_min,
        "lv_min": lv_min,
        "L_ok": l_ok,
        "V_ok": v_ok,
        "passed_completeness": passed,
    }


def print_rubric() -> None:
    print("=== MUST (aprobar) ===")
    for i, m in enumerate(MUST_HAVE, 1):
        print(f"  {i}. [{m['id']}] {m['label']}")
    print("=== STRETCH (bonus) ===")
    for s in STRETCH:
        print(f"  - [{s['id']}] {s['label']}")
    print("=== FUERA DE SCOPE ===")
    for x in OUT_OF_SCOPE:
        print(f"  - {x}")

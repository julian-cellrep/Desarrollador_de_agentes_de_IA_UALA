"""Corpus mínimo (didáctico) — mismo espíritu que el toy corpus de clase-08.

No reemplaza el RAG real del TP (MDN). Solo alcanza para que el agente
pueda ejercitar la rama 'documentación' sin levantar Chroma/Bedrock.
"""

from __future__ import annotations

DOCS = [
    {
        "id": "apis-001",
        "texto": (
            "La Converse API de Bedrock unifica la forma de llamar a distintos modelos: "
            "cambia el modelId, no el código."
        ),
        "doc": "guia-apis",
    },
    {
        "id": "apis-002",
        "texto": (
            "toolConfig en Converse declara las tools disponibles. Si no pasás toolConfig, "
            "el modelo no puede invocar herramientas en esa llamada."
        ),
        "doc": "guia-apis",
    },
    {
        "id": "js-001",
        "texto": (
            "Promise.allSettled espera a que todas las promesas terminen y devuelve el "
            "estado de cada una, sin fallar si alguna se rechaza."
        ),
        "doc": "mdn-promises",
    },
]


def buscar(consulta: str, k: int = 2) -> list[dict]:
    """Recuperación toy por overlap de tokens (no es embeddings)."""
    q = {t.lower() for t in consulta.split() if len(t) > 3}
    if not q:
        return []
    scored = []
    for d in DOCS:
        toks = {t.lower() for t in d["texto"].split() if len(t) > 3}
        score = len(q & toks)
        if score:
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    return [
        {"chunk_id": d["id"], "texto": d["texto"], "doc": d["doc"], "score": s}
        for s, d in scored[:k]
    ]

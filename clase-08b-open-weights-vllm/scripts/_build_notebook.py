#!/usr/bin/env python3
"""Genera clase-08b.ipynb. Correr una vez desde esta carpeta o la raíz del repo."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clase-08b.ipynb"

nb: dict = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": [],
}


def md(src: str) -> None:
    nb["cells"].append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": src.splitlines(keepends=True),
        }
    )


def code(src: str) -> None:
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }
    )


md(
    """# Clase 8b — Modelos open weights y serving con vLLM

Correspondencia con el [apunte](apunte.md):

| Sección notebook | Apunte |
|---|---|
| 1. Open weights vs API | §1–§2 |
| 2. Calculadora de break-even | §3 |
| 3. Cliente contra vLLM | §5–§6 |
| 4. Leer `/metrics` | §7 |
| 5. Laboratorio | §8 |

Sin GPU podés completar §1–§2 y dejar §3–§4 apuntando a un endpoint remoto (`VLLM_BASE_URL`).
"""
)

md("## Setup")

code(
    """from __future__ import annotations

import os
import time
import statistics
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()  # raíz del repo o cwd

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "changeme")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen2.5-7b")

print("base_url =", VLLM_BASE_URL)
print("model    =", VLLM_MODEL)
"""
)

md(
    """## 1. Open weights vs API (§1–§2)

Antes de costos: candidatos, licencia y si hay checkpoint cuantizado.
"""
)

code(
    """candidatos = [
    {
        "id": "Qwen/Qwen2.5-7B-Instruct",
        "licencia": "Apache-2.0",
        "params": "7B",
        "quant": "BF16 cabe en 24 GB; hay AWQ/GPTQ si se quiere más KV",
        "notas": "Default de la clase y de la 7c; tool calling nativo",
    },
    {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "licencia": "Llama Community License (revisar uso comercial)",
        "params": "8B",
        "quant": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        "notas": "Alternativa; gated en HF; AWQ para más concurrencia en 24 GB",
    },
    {
        "id": "mistralai/Mistral-7B-Instruct-v0.3",
        "licencia": "Apache-2.0",
        "params": "7B",
        "quant": "AWQ disponibles",
        "notas": "Baseline clásico de serving",
    },
]

for c in candidatos:
    print(f"- {c['id']}")
    print(f"  licencia={c['licencia']} | quant={c['quant']}")
    print(f"  {c['notas']}\\n")
"""
)

md(
    """## 2. Calculadora de break-even (§3)

Modelo simple del apunte: costo API por request vs costo mensual de una GPU 24×7.
"""
)

code(
    """@dataclass
class ApiPricing:
    input_usd_per_mtok: float
    output_usd_per_mtok: float


@dataclass
class Traffic:
    requests_per_day: float
    input_tokens: float
    output_tokens: float


@dataclass
class GpuCost:
    usd_per_hour: float
    hours_per_month: float = 24 * 30


def cost_per_request(api: ApiPricing, traffic: Traffic) -> float:
    return (
        traffic.input_tokens / 1e6 * api.input_usd_per_mtok
        + traffic.output_tokens / 1e6 * api.output_usd_per_mtok
    )


def monthly_api_cost(api: ApiPricing, traffic: Traffic) -> float:
    return cost_per_request(api, traffic) * traffic.requests_per_day * 30


def monthly_gpu_cost(gpu: GpuCost) -> float:
    return gpu.usd_per_hour * gpu.hours_per_month


def breakeven_requests_per_day(api: ApiPricing, traffic: Traffic, gpu: GpuCost) -> float:
    cpr = cost_per_request(api, traffic)
    if cpr <= 0:
        return float("inf")
    return monthly_gpu_cost(gpu) / (cpr * 30)


# Escenario didáctico (números orientativos — ajustar a precios reales)
api = ApiPricing(input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)
traffic = Traffic(requests_per_day=800, input_tokens=4000, output_tokens=500)
gpu = GpuCost(usd_per_hour=0.80)  # ~ g6.xlarge

cpr = cost_per_request(api, traffic)
be = breakeven_requests_per_day(api, traffic, gpu)

print(f"USD / request (API):     {cpr:.4f}")
print(f"USD / mes API (@ {traffic.requests_per_day:.0f} req/día): {monthly_api_cost(api, traffic):,.0f}")
print(f"USD / mes GPU 24×7:      {monthly_gpu_cost(gpu):,.0f}")
print(f"Break-even (req/día):    {be:,.0f}")
"""
)

code(
    """# Curva: costo mensual API vs GPU fija, variando requests/día
days = np.linspace(50, 4000, 80)
api_costs = [
    monthly_api_cost(api, Traffic(d, traffic.input_tokens, traffic.output_tokens))
    for d in days
]
gpu_line = [monthly_gpu_cost(gpu)] * len(days)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(days, api_costs, label="Costo API / mes")
ax.plot(days, gpu_line, label="Costo GPU 24×7 / mes", linestyle="--")
ax.axvline(be, color="gray", linestyle=":", label=f"break-even ≈ {be:.0f} req/día")
ax.set_xlabel("Requests / día")
ax.set_ylabel("USD / mes")
ax.set_title("Break-even API vs self-hosted (escenario didáctico)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
)

md(
    """### Sensibilidad: ¿qué pasa si el agente multiplica tokens?

Un loop de tools + juez puede 3–10× los tokens. Recalculá el break-even con un multiplicador.
"""
)

code(
    """def breakeven_with_multiplier(mult: float) -> float:
    t = Traffic(
        requests_per_day=traffic.requests_per_day,
        input_tokens=traffic.input_tokens * mult,
        output_tokens=traffic.output_tokens * mult,
    )
    return breakeven_requests_per_day(api, t, gpu)

for m in (1, 2, 5, 10):
    print(f"multiplicador ×{m:>2}: break-even ≈ {breakeven_with_multiplier(m):,.0f} req/día")
"""
)

md(
    """## 3. Cliente contra vLLM (§5–§6)

Requiere un servidor levantado (`deploy/docker-compose.yml` o un endpoint remoto).
"""
)

code(
    """def vllm_reachable(timeout: float = 2.0) -> bool:
    try:
        r = requests.get(
            f"{VLLM_BASE_URL.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {VLLM_API_KEY}"},
            timeout=timeout,
        )
        return r.status_code == 200
    except requests.RequestException:
        return False


ONLINE = vllm_reachable()
print("vLLM reachable:", ONLINE)
if ONLINE:
    from openai import OpenAI
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    models = client.models.list()
    print("models:", [m.id for m in models.data])
else:
    client = None
    print("Saltá las celdas 3–4 o definí VLLM_BASE_URL a un endpoint accesible.")
"""
)

code(
    """if client is None:
    print("skip: sin servidor")
else:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[
            {"role": "system", "content": "Respondé en una sola oración."},
            {"role": "user", "content": "¿Qué es PagedAttention en una frase?"},
        ],
        temperature=0,
        max_tokens=64,
    )
    dt = time.perf_counter() - t0
    print(resp.choices[0].message.content)
    print(f"e2e_s={dt:.3f} usage={resp.usage}")
"""
)

md(
    """## 4. Mediciones: latencia concurrente y `/metrics` (§7)

El SDK OpenAI no expone TTFT salvo streaming. Acá medimos e2e con concurrencia y leemos gauges de Prometheus.
"""
)

code(
    """def one_request(prompt: str = "Decí solo la palabra ok.") -> float:
    assert client is not None
    t0 = time.perf_counter()
    client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=8,
    )
    return time.perf_counter() - t0


def bench_concurrent(n: int, workers: int) -> list[float]:
    assert client is not None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one_request) for _ in range(n)]
        return [f.result() for f in as_completed(futs)]


if client is None:
    print("skip")
else:
    for workers in (1, 4):
        samples = bench_concurrent(n=8, workers=workers)
        print(
            f"workers={workers}  n={len(samples)}  "
            f"p50={statistics.median(samples):.3f}s  "
            f"p95={np.percentile(samples, 95):.3f}s  "
            f"mean={statistics.mean(samples):.3f}s"
        )
"""
)

code(
    """def fetch_metrics() -> str:
    # /metrics vive en el host del server, no bajo /v1
    root = VLLM_BASE_URL.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    r = requests.get(f"{root}/metrics", timeout=5)
    r.raise_for_status()
    return r.text


INTERESTING = (
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage",
    "gpu_cache_usage",
    "time_to_first_token",
    "e2e_request_latency",
    "prompt_tokens",
    "generation_tokens",
)

if client is None:
    print("skip")
else:
    text = fetch_metrics()
    lines = [
        ln for ln in text.splitlines()
        if ln and not ln.startswith("#") and any(k in ln for k in INTERESTING)
    ]
    print("\\n".join(lines[:40]))
    print(f"\\n… {len(lines)} líneas relevantes de {len(text.splitlines())} totales")
"""
)

md(
    """## 5. Laboratorio (§8)

1. Ajustá `ApiPricing`, `Traffic` y `GpuCost` a un caso real de tu equipo. ¿Dónde cae el break-even?
2. Si tenés GPU: levantá `deploy/docker-compose.yml`, corré esta notebook y `scripts/bench_smoke.sh`.
3. Cambiá solo `VLLM_MAX_MODEL_LEN` (p. ej. 8192 → 4096), regenerá carga y mirá `kv_cache_usage` + p95.
4. Escribí ½ página: ¿API, self-hosted o híbrido? Justificá con números + riesgo de datos.

### Checklist rápido

- [ ] Licencia del modelo revisada
- [ ] `max-model-len` alineado al producto
- [ ] `/metrics` scrapeado (Prometheus)
- [ ] Eval de calidad (Clase 6) contra el modelo self-hosted
"""
)


def main() -> None:
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()

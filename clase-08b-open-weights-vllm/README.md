# Clase 8b — Modelos open weights y serving con vLLM

Hasta acá el curso consumió modelos vía API (OpenAI, Anthropic, Bedrock). Esta clase cierra el arco de **infraestructura de inferencia**: cuándo y cómo servir modelos de pesos abiertos con [vLLM](https://vllm.ai/), en qué máquinas de AWS, cómo tunear memoria/contexto, y cómo medir y registrar performance (Prometheus/Grafana).

## Contenido de esta carpeta

- `apunte.md`: marco teórico (por qué self-hosting, landscape de engines, vLLM, AWS, tuning, métricas). Lectura principal de la clase.
- `clase-08b.ipynb`: notebook con calculadora de break-even de costos, cliente OpenAI-compatible contra vLLM, lectura de `/metrics` y un laboratorio.
- `deploy/`: stack Docker Compose de referencia (vLLM + Prometheus + Grafana) y configs listas para adaptar.
- `scripts/bench_smoke.sh`: humo de latencia/throughput contra un endpoint OpenAI-compatible.
- `requirements.txt`: dependencias del notebook (no hace falta instalar vLLM en la laptop: el servidor corre en la GPU).

## Qué se asume

El programa da por sabidos Docker, APIs y CI/CD. Acá no se enseña “cómo levantar un contenedor”; se enseña **qué knobs importan para LLMs** (KV-cache, `max-model-len`, cuantización, continuous batching) y cómo decidir si self-hosting se justifica.

Para la parte práctica de serving hace falta una máquina con GPU NVIDIA (local o EC2 `g5`/`g6`/`p4`/`p5`). El default es **Qwen2.5-7B-Instruct** (~14–16 GB BF16). Sin GPU se puede seguir el apunte y correr solo las celdas de costos y de cliente contra un endpoint remoto.

## Cómo correr el notebook

Desde la raíz del repo:

```bash
pip install -r clase-08b-open-weights-vllm/requirements.txt
jupyter notebook clase-08b-open-weights-vllm/clase-08b.ipynb
```

Variables útiles (ver también `.env.example` del repo):

```bash
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_API_KEY=changeme
VLLM_MODEL=qwen2.5-7b   # --served-model-name del servidor (default: Qwen2.5-7B-Instruct)
```

## Cómo levantar el stack de demo (GPU)

En una instancia con NVIDIA Container Toolkit:

```bash
cd clase-08b-open-weights-vllm/deploy
cp .env.example .env   # completar HF_TOKEN / VLLM_API_KEY
docker compose up -d
```

- API OpenAI-compatible: `http://<host>:8000/v1`
- Métricas Prometheus: `http://<host>:8000/metrics`
- Prometheus UI: `http://<host>:9090`
- Grafana: `http://<host>:3000` (admin / ver `.env`)

## Correspondencia apunte ↔ notebook

| Notebook | Apunte |
|---|---|
| 1. Open weights vs API | §1–§2 |
| 2. Calculadora de break-even | §3 |
| 3. Cliente contra vLLM | §5–§6 |
| 4. Leer `/metrics` y TTFT | §7 |
| 5. Laboratorio | §8 |

## Lecturas

Obligatorias antes de la clase: §1–§3 del apunte y la página de [Production Metrics](https://docs.vllm.ai/en/latest/usage/metrics/) de vLLM.

Recomendadas: PagedAttention (Kwon et al., 2023) y el ejemplo oficial [Prometheus + Grafana](https://docs.vllm.ai/en/stable/examples/observability/prometheus_grafana/).

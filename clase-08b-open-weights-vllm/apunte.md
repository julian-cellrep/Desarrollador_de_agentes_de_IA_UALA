# Apunte — Clase 8b: Modelos open weights y serving con vLLM

> **Cómo usar este apunte.** El notebook muestra *cómo* se calcula el break-even y *cómo* se habla con un servidor vLLM; este documento explica *por qué* self-hosting, *cuándo* se justifica y *qué* knobs importan en producción. Las referencias entre corchetes remiten a **Fuentes**.
>
> **Lectura obligatoria antes de la clase:** §1–§3 de este apunte y [4] (métricas de producción de vLLM).
> **Lectura recomendada después:** [1] (PagedAttention) y [5] (ejemplo Prometheus/Grafana).
>
> **Prerrequisito:** el curso asume que ya sabés desplegar con Docker/APIs. Acá no se enseña contenedores desde cero; se enseña el problema específico de **servir LLMs**.

---

## Fuentes

**[1] Kwon, W. et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.** https://arxiv.org/abs/2309.06180  
- *Qué contiene:* el paper de vLLM. Introduce PagedAttention (KV-cache en páginas no contiguas, estilo memoria virtual) y continuous batching; muestra ganancias grandes de throughput frente a sistemas que reservan bloques contiguos por secuencia.  
- *Por qué está:* es la justificación técnica de por qué vLLM (y no un `transformers` ingenuo) es el motor de serving de esta clase (§4).

**[2] vLLM Project. *Documentación*: Getting Started, `vllm serve`, Configuration.** https://docs.vllm.ai/ — https://docs.vllm.ai/en/stable/cli/serve/  
- *Qué contiene:* CLI oficial (`vllm serve`), flags de contexto (`--max-model-len`), memoria (`--gpu-memory-utilization`, `--kv-cache-memory-bytes`), paralelismo (`--tensor-parallel-size`), cuantización y API OpenAI-compatible.  
- *Por qué está:* fuente normativa de la configuración que usamos en §5.

**[3] AWS. *Deep Learning Containers — vLLM configuration*.** https://aws.github.io/deep-learning-containers/vllm/configuration/  
- *Qué contiene:* imágenes oficiales de vLLM en ECR para EC2/EKS y SageMaker; mapeo de flags y variables `SM_VLLM_*`.  
- *Por qué está:* camino concreto de despliegue en AWS sin armar la imagen desde cero (§5.2).

**[4] vLLM. *Production Metrics*.** https://docs.vllm.ai/en/latest/usage/metrics/  
- *Qué contiene:* endpoint `/metrics` (Prometheus), contadores de tokens, gauges de cola y KV-cache, histogramas de TTFT y latencia e2e.  
- *Por qué está:* base de §7.

**[5] vLLM. *Prometheus and Grafana example*.** https://docs.vllm.ai/en/stable/examples/observability/prometheus_grafana/  
- *Qué contiene:* `docker compose` de referencia para scrapear vLLM y visualizar en Grafana.  
- *Por qué está:* el stack de `deploy/` de esta carpeta se apoya en ese patrón.

**[6] AWS. *EC2 On-Demand pricing* (instancias GPU) y listados públicos actualizados.** https://aws.amazon.com/ec2/pricing/on-demand/ — precios de referencia también en https://instances.usage.ai/aws/ec2/category/gpu  
- *Qué contiene:* tarifas horarias de familias `g5`/`g6`/`p4`/`p5`.  
- *Por qué está:* insumos del cálculo de break-even (§3). **Los números del apunte son orientativos (us-east-1, Linux, on-demand, dic-2026); siempre verificá el price list actual.**

**[7] Hugging Face. *Model licenses / Open LLM* (guía de licencias y “open weights”).** https://huggingface.co/docs/hub/model-cards#model-card-metadata  
- *Qué contiene:* cómo leer licencias de modelos (Apache-2.0, Llama Community License, etc.) y qué implica “open weights” frente a “open source” estricto.  
- *Por qué está:* §1: no todo modelo descargable es libre de uso comercial.

---

## De dónde venimos

En las clases anteriores el LLM era un **servicio externo**: pagás por token, no operás la GPU, y el contrato es la API del proveedor. Eso alcanza para prototipar y para muchos sistemas en producción. Pero en una organización como Ualá aparecen preguntas que la API no responde sola:

- ¿Podemos dejar de mandar prompts con datos sensibles a un proveedor de terceros?
- ¿A partir de qué volumen el costo por token supera el de una GPU encendida 24×7?
- ¿Podemos fijar latencia y throughput con knobs propios, en vez de esperar la cola del proveedor?
- ¿Qué modelos open weights son “suficientes” para un agente con tools, y cómo los servimos?

Esta clase responde esas preguntas con un motor concreto: **vLLM**, un servidor de inferencia open source con API compatible con OpenAI, pensado para alto throughput en GPU.

```mermaid
flowchart LR
    A["Agente / RAG / notebook<br/>(mismo cliente OpenAI-compatible)"] --> B{"¿Dónde vive el modelo?"}
    B --> C["API cerrada<br/>OpenAI / Anthropic / Bedrock"]
    B --> D["Self-hosted<br/>vLLM + GPU AWS"]
    D --> E["Prometheus / Grafana<br/>métricas propias"]
```

### Mapa del apunte

| Sección | Tema | Qué se practica |
|---|---|---|
| 1 | Open weights vs open source vs API | Distinguir licencias y riesgos |
| 2 | Por qué self-hosting (más allá del costo) | Criterios de decisión |
| 3 | Cuándo se justifica: break-even de costos | Calculadora en el notebook |
| 4 | Landscape de engines y por qué vLLM | Elegir motor |
| 5 | Instanciar: AWS, Docker, tuning de memoria | Compose + flags |
| 6 | Integrar el cliente (API OpenAI-compatible) | Llamadas desde el notebook |
| 7 | Performance y registro (Prometheus) | `/metrics`, TTFT, cola, KV |
| 8 | Laboratorio y checklist de producción | Cerrar el circuito |

---

## 1. Open weights, open source y “modelo abierto”

Antes del costo, hay que fijar vocabulario. En la práctica se mezclan tres cosas distintas:

| Término | Qué significa | Ejemplo típico |
|---|---|---|
| **API cerrada** | Solo consumís el modelo por HTTP; no hay pesos | GPT-4o, Claude Sonnet vía API |
| **Open weights** | Los pesos se pueden descargar; la licencia puede restringir uso comercial, fine-tuning o redistribución | Llama 3.x (licencia Meta), muchos checkpoints en Hugging Face |
| **Open source (estricto)** | Código + pesos + datos + licencia permisiva tipo OSI | Menos frecuente en LLMs grandes; mirá la licencia caso por caso |

**Criterio del curso:** “modelo abierto” en esta clase = **pesos descargables + licencia compatible con el caso de uso de Ualá**. Antes de desplegar en producción: leer la *model card*, la licencia y si hace falta aceptar términos en Hugging Face (`HF_TOKEN`).

Implicaciones para un agente:

- **Calidad:** un 70B open weights bien servido puede acercarse a un modelo cerrado chico/mediano en muchas tareas; no asumás paridad con el frontier del proveedor.
- **Tool calling / structured outputs:** no todos los open weights lo soportan igual; hay que validar con el mismo contrato Pydantic que ya usan en el curso. El default de esta clase es **Qwen2.5-7B-Instruct**: Apache-2.0, tool calling nativo, ~14–16 GB en BF16 (entra en una GPU de 24 GB con margen de KV) y es el mismo modelo local de la Clase 7c. Llama 3.1-8B queda como alternativa (licencia Meta; conviene AWQ en 24 GB si se quiere más concurrencia).
- **Gobernanza:** self-hosting no elimina responsabilidad: sigue haciendo falta logging, filtros y controles de tools (Clases 7–8).

> **▶ Práctica** — notebook, sección 1: listar 2–3 candidatos open weights para un agente de tickets y anotar licencia + tamaño + si hay checkpoint cuantizado (AWQ/GPTQ/FP8).

---

## 2. Por qué servir open weights (y cuándo no)

### 2.1 Razones que suelen importar

1. **Costo a escala.** Con tráfico alto y estable, el costo marginal de un token en API supera el de amortizar una GPU. §3 cuantifica el umbral.
2. **Privacidad y residencia de datos.** Prompts con PII, datos financieros o políticas internas no salen de la VPC.
3. **Control de latencia y capacidad.** Fijás el SLA (TTFT p95, tokens/s) y el tamaño de cola; no dependés de rate limits ajenos.
4. **Customización.** Fine-tuning, LoRA adapters, prompts de sistema largos con *prefix caching*, modelos de dominio.
5. **Independencia de proveedor.** El cliente habla OpenAI-compatible: cambiar de Claude API a Qwen (o Llama) en vLLM es cambiar `base_url` + modelo (si el contrato de tools aguanta).

### 2.2 Razones para *no* self-hostear (todavía)

- Tráfico **bajo o muy spiky** (la GPU ociosa cuesta igual).
- Necesitás el **frontier** del proveedor (razonamiento difícil, multimodal de punta).
- El equipo no puede operar GPU (drivers, OOM, versionado de CUDA, on-call).
- El modelo open weights **no cumple** calidad mínima en tu eval set (Clase 6).

**Criterio del curso:** self-hosting es una decisión de **unit economics + riesgo + capacidad operativa**, no una medalla de ingeniería. Empezá midiendo tokens/día reales del sistema actual.

```mermaid
flowchart TD
    Q["¿Hay eval set y tráfico medido?"] -->|No| M["Medí primero<br/>(Clase 6 + logs de tokens)"]
    Q -->|Sí| P{"¿Datos sensibles<br/>o residency?"}
    P -->|Sí| SH["Sesgar a self-host / VPC"]
    P -->|No| C{"¿Break-even de costo<br/>favorable?"}
    C -->|Sí| SH2["Probar vLLM en staging"]
    C -->|No| API["Seguir en API<br/>o híbrido"]
    SH --> H["Híbrido posible:<br/>ruteo por sensibilidad"]
    SH2 --> H
```

---

## 3. Costos: cuándo se justifica

### 3.1 Modelo mental

Costo API (mensual) ≈  
`(tokens_entrada + tokens_salida) × precio_por_token`  
(+ overhead de retries, judges, embeddings).

Costo self-hosted (mensual) ≈  
`horas_GPU × $/hora`  
(+ almacenamiento del checkpoint, egress, observabilidad, personas de on-call).

El **break-even** es el volumen de tokens (o de requests) donde ambos se cruzan. Abajo: números **orientativos** us-east-1 Linux on-demand (dic-2026). Verificá siempre [6].

### 3.2 Referencia rápida de instancias GPU (AWS)

| Instancia | GPU | VRAM | Uso típico con vLLM | ~$/hora on-demand |
|---|---|---|---|---|
| `g6.xlarge` | 1× L4 | 24 GB | 7B–8B (FP16 o cuantizado), demos | ~0.80 |
| `g5.xlarge` | 1× A10G | 24 GB | Similar a g6; a veces más disponible | ~1.01 |
| `g6.12xlarge` | 4× L4 | 4×24 GB | 70B cuantizado con TP=4, o varios réplicas 8B | ~4.60 |
| `g5.12xlarge` | 4× A10G | 4×24 GB | Idem | ~5.67 |
| `p4d.24xlarge` | 8× A100 40GB | 320 GB | 70B+ FP16, alto throughput | ~21.96 |
| `p5.4xlarge` | 1× H100 80GB | 80 GB | 70B FP8/FP16, baja latencia | ~6.88 |
| `p5.48xlarge` | 8× H100 | 640 GB | Serving grande / multi-modelo | ~55.04 |

Spot / Reserved / Savings Plans bajan el $/hora; Capacity Blocks fijan capacidad de H100/A100. Para un cálculo serio, usá el precio **efectivo** que pagan en la cuenta de Ualá.

### 3.3 Ejemplo de break-even (orden de magnitud)

Supuestos didácticos (no son precios de contrato reales):

- API de un modelo “bueno”: **$3 / MTok entrada**, **$15 / MTok salida** (orden Claude/GPT).
- Mix de tráfico agente: 4k tokens in + 0.5k out por request → **~0.0195 USD/request**.
- GPU: `g6.xlarge` a **$0.80/h** → **$576/mes** si corre 24×7.
- Modelo self-hosted: Qwen2.5-7B-Instruct (BF16) en esa GPU.

Break-even en requests/mes:

\[
R \approx \frac{576}{0.0195} \approx 29\,500\ \text{requests/mes}
\]

≈ **1.000 requests/día**. Por debajo, la API suele ganar (salvo privacidad). Por encima, con utilización decente de la GPU, self-hosting empieza a pagar — y más aún si el mix tiene muchas salidas caras o jueces LLM.

Si el mismo tráfico exigiera un **70B** en `p5.4xlarge` ($6.88/h → ~$5.000/mes), el umbral sube un orden de magnitud: self-hosting solo se justifica con mucho volumen, o con un requisito duro de privacidad/control.

### 3.4 Costos ocultos (no olvidarlos)

- **Idle time:** una GPU al 10% de utilización sigue costando el 100% del $/hora.
- **Multiplicadores de agentes:** tool loops, retries, LLM-as-judge (Clase 6) multiplican tokens.
- **Ingeniería:** dashboards, alertas, upgrades de CUDA/vLLM, capacity planning.
- **Calidad:** si el open weights baja el pass^k del agente, el “ahorro” se come en tickets mal resueltos.

> **▶ Práctica** — notebook, sección 2: calculadora interactiva. Ingresá tokens/día, mix in/out, precio API y $/hora GPU; obtené el break-even y un gráfico simple.

---

## 4. Landscape: por qué vLLM

| Engine | Fortaleza | Cuándo mirarlo |
|---|---|---|
| **Ollama** | Friction mínima en laptop | Prototipo local, no producción multi-usuario |
| **TGI** (HF) | Integración HF, simple | Serving “estándar” sin exprimir throughput |
| **TensorRT-LLM** | Pico de perf en NVIDIA | Equipo con tiempo de compilar engines |
| **SGLang** | Structured generation / radices | Workloads con muchos JSON/constrained |
| **vLLM** | Throughput, PagedAttention, API OpenAI, ecosistema | **Default de esta clase para producción** |

vLLM destaca por:

1. **PagedAttention** [1]: el KV-cache se pagina; menos fragmentación → más requests concurrentes en la misma VRAM.
2. **Continuous batching:** nuevas requests entran al batch en cada step, no esperan a que termine el batch anterior.
3. **API OpenAI-compatible** (`/v1/chat/completions`): el cliente del curso casi no cambia.
4. **Métricas Prometheus de fábrica** (`/metrics`) [4].

Para agentes con el mismo system prompt en todas las llamadas, activar **prefix caching** evita recomputar el prefijo compartido (mejor TTFT y menos GPU en prefill).

---

## 5. Cómo se instancian: AWS, Docker y tuning

### 5.1 Elección de máquina (regla práctica)

| Modelo (orden de magnitud) | Precisión | GPU mínima razonable |
|---|---|---|
| 7B–8B | FP16/BF16 | 1× 24 GB (L4/A10G) |
| 7B–8B | AWQ/GPTQ 4-bit | 1× 16–24 GB; sobra VRAM para KV → más concurrencia |
| 70B | FP16 | varias A100/H100 (tensor parallel) |
| 70B | 4-bit | a menudo 1–2× 48–80 GB o 4× 24 GB con TP |
| 405B / MoE enormes | — | multi-nodo; fuera del alcance de la clase |

**Tensor parallel (`--tensor-parallel-size`)** parte el modelo entre GPUs del **mismo** nodo. Tiene que coincidir con la cantidad de GPUs que le pasás al contenedor. Subí `--shm-size` (o `ipc: host`): NCCL necesita shared memory generosa.

### 5.2 Docker: patrón mínimo

Imagen oficial (pinneá un tag; no uses `latest` en prod):

```bash
docker run -d --name vllm \
  --gpus all \
  --shm-size=8g \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_API_KEY \
  vllm/vllm-openai:v0.8.5 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --port 8000
```

Para Llama 3.1-8B cuantizado (alternativa; modelo gated, hace falta `HUGGING_FACE_HUB_TOKEN` y `--quantization awq`):

```bash
  --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
  --served-model-name llama-3.1-8b \
  --quantization awq
```

En AWS también podés usar las imágenes de **Deep Learning Containers** [3] (`public.ecr.aws/deep-learning-containers/vllm:server-cuda`) con los mismos flags.

El `deploy/docker-compose.yml` de esta carpeta arma vLLM + Prometheus + Grafana juntos.

### 5.3 Memoria: dónde se va la VRAM

Aproximación útil:

\[
\text{VRAM} \approx \underbrace{\text{pesos del modelo}}_{\text{fijos}} + \underbrace{\text{KV-cache}}_{\text{crece con contexto × concurrencia}} + \underbrace{\text{activaciones / overhead}}_{\text{margen}}
\]

Knobs que más importan:

| Flag | Efecto |
|---|---|
| `--max-model-len` | Tope de tokens (prompt + salida). Bajarlo **libera KV-cache** → más requests en paralelo. Si nadie necesita 128k, no reserves 128k. |
| `--gpu-memory-utilization` | Fracción de VRAM que vLLM usa (típico 0.85–0.95). Más alto = más KV, menos margen ante OOM. |
| `--kv-cache-memory-bytes` | Tope explícito de KV (cuando querés control fino). |
| `--quantization` / dtype | Pesos más chicos → más VRAM para KV o para un modelo más grande. |
| `--enable-prefix-caching` | Reusa KV de prefijos repetidos (system prompts de agentes). |
| `--enforce-eager` | Desactiva CUDA graphs: arranca más simple, suele ser **más lento**; útil para debug. |
| `--tensor-parallel-size` | Shardea pesos; obligatorio si el modelo no entra en una GPU. |

**Criterio del curso:** primero fijá el **contexto real** del producto (RAG + historial + tools), después cuantizá si hace falta, después subí concurrencia. Reservar 128k “por las dudas” en un 8B es la forma más cara de quedarse sin batch.

```mermaid
flowchart TB
    VRAM["VRAM de la GPU"] --> W["Pesos<br/>(modelo + dtype/quant)"]
    VRAM --> KV["KV-cache<br/>(max-model-len × #secuencias)"]
    VRAM --> O["Overhead CUDA / graphs"]
    KV --> T["Throughput<br/>(requests concurrentes)"]
    W --> T
```

### 5.4 Healthchecks y arranque

- El primer pull del modelo puede tardar **minutos** (decenas de GB). Montá el cache de Hugging Face en un volumen.
- Readiness: no marques “ready” hasta que `/v1/models` responda; el proceso puede estar vivo y aún cargando pesos.
- Autenticación: preferí `VLLM_API_KEY` por entorno, no `--api-key` en la línea de comando (aparece en `ps` / `docker inspect`).

> **▶ Práctica** — notebook + `deploy/`: levantar el compose (si hay GPU), pegarle con el cliente OpenAI, y cambiar solo `--max-model-len` para ver el impacto en `vllm:kv_cache_usage_perc` bajo carga.

---

## 6. Integración con el stack del curso

vLLM expone el mismo shape que OpenAI:

- `POST /v1/chat/completions`
- `GET /v1/models`
- `GET /metrics` (Prometheus; no es OpenAI)

Desde Python:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="changeme",  # VLLM_API_KEY
)
resp = client.chat.completions.create(
    model="qwen2.5-7b",  # --served-model-name
    messages=[
        {"role": "system", "content": "Sos un asistente de tickets."},
        {"role": "user", "content": "¿Cuál es el estado del ticket 42?"},
    ],
    temperature=0,
)
```

Si el curso ya tiene un `LLMProvider` agnóstico, un backend `vllm` es básicamente el backend OpenAI con otro `base_url`. Los contratos de structured output / tools hay que **re-validar** por modelo: el wire protocol puede ser compatible y el modelo no.

**Patrón híbrido recomendable:** router por política (dato sensible → vLLM en VPC; tarea difícil → Claude/GPT) reutilizando la misma interfaz.

---

## 7. Mediciones de performance y registro

### 7.1 Qué medir (antes del dashboard)

Para un servidor de LLM, las preguntas operativas son:

| Pregunta | Métrica típica |
|---|---|
| ¿Qué tan rápido siente el usuario la primera respuesta? | **TTFT** (time to first token), p50/p95/p99 |
| ¿Cuánto tarda el request completo? | Latencia **e2e**, p95/p99 |
| ¿Cuánta capacidad queda? | `num_requests_waiting`, `kv_cache_usage_perc` |
| ¿Estamos aprovechando la GPU? | tokens/s de generación, utilización KV, batch size efectivo |
| ¿Fallamos? | tasa 5xx, rechazos por cola llena |

Throughput en tokens/s sin percentiles de latencia engaña: podés maximizar batch y destruir el p99.

### 7.2 Prometheus en vLLM

vLLM expone `/metrics` en el mismo puerto del API server [4]. Métricas clave (nombres exactos pueden variar levemente entre versiones; verificá con `curl`):

- `vllm:num_requests_running` / `vllm:num_requests_waiting`
- `vllm:kv_cache_usage_perc` (o `gpu_cache_usage_perc` en docs/guías)
- `vllm:time_to_first_token_seconds` (histograma)
- `vllm:e2e_request_latency_seconds` (histograma)
- Contadores de tokens de prompt/generación

El `deploy/` scrapea ese endpoint cada 5–15s y Grafana grafica percentiles con `histogram_quantile`.

Ejemplos de consultas:

```promql
histogram_quantile(
  0.95,
  sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m]))
)

vllm:num_requests_waiting

vllm:kv_cache_usage_perc
```

### 7.3 Alertas mínimas (criterio del curso)

1. **Cola:** `num_requests_waiting` > umbral por > 2 min → falta capacidad o hay prefill gigante.
2. **KV saturado:** uso de KV-cache > ~0.95 sostenido → OOMs / rechazos inminentes; bajar contexto, subir GPU o réplicas.
3. **TTFT p99** por encima del SLA del producto.
4. **Tasa de error** del reverse proxy / del servidor.

### 7.4 Benchmarks

Antes de producción:

```bash
# humo local (scripts/bench_smoke.sh)
# o el bench oficial de vLLM:
vllm bench serve \
  --model <served-name> \
  --base-url http://localhost:8000 \
  --endpoint /v1/completions \
  --request-rate 4
```

Usá un dataset **parecido al tráfico real** (largos de prompt de RAG/agente, no solo prompts de 20 tokens). Medí TTFT y e2e en p95/p99, no solo el promedio.

> **▶ Práctica** — notebook, sección 4: leer `/metrics`, disparar N requests concurrentes y observar cómo se mueven cola, KV y TTFT.

---

## 8. Laboratorio y checklist

### Laboratorio

1. Completar la calculadora de break-even con un escenario realista de tu equipo (tokens/día, mix, modelo API de referencia).
2. (Con GPU) Levantar `deploy/docker-compose.yml` (Qwen2.5-7B por defecto) y un `--max-model-len` acorde a tu RAG.
3. Pegarle desde el notebook; registrar TTFT p50/p95 a 1 y a N requests concurrentes.
4. Bajar `max-model-len` a la mitad y repetir: ¿subió la concurrencia sostenible? ¿cambió el KV usage?
5. Escribir en ½ página: *¿self-hosting se justifica para este caso? ¿híbrido?*

### Checklist de producción (mínimo)

- [ ] Tag de imagen vLLM **pinneado**
- [ ] Licencia del modelo revisada para uso comercial
- [ ] `max-model-len` alineado al producto (no al máximo del paper)
- [ ] Prefijo de sistema estable + prefix caching si aplica
- [ ] `/metrics` scrapeado; alertas de cola, KV y TTFT p99
- [ ] Auth en el endpoint (API key / mTLS / solo VPC)
- [ ] Volumen de cache HF persistente
- [ ] Eval de calidad (Clase 6) corriendo contra el modelo self-hosted
- [ ] Runbook de OOM / restart / rollback de versión

---

## Cierre

Self-hosting con vLLM no reemplaza a las APIs cerradas: **complementa**. La decisión correcta sale de tres números (calidad en tu eval, tokens reales, $/hora GPU efectivo) y de un requisito de datos. El resto es ingeniería de serving: memoria, batching y métricas — el mismo rigor que ya aplican a agentes y RAG, ahora del lado del modelo.

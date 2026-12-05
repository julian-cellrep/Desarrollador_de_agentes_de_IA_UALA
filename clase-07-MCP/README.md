# Clase 7 — MCP (y fundamentos de tool calling)

## Contenido de esta carpeta

- `01-tool-calling-review.ipynb`: revisión de tool calling **bajo el capó** con `Qwen/Qwen2.5-7B-Instruct`. El foco es ver exactamente cómo el chat template inyecta los schemas de herramientas en el contexto, cómo el modelo emite `<tool_call>`, y cómo se reinyectan los resultados.
- `tools.py`: tools + schemas (`TOOLS`) + mapa `TOOL_IMPL`. Clima vía [Open-Meteo](https://open-meteo.com/); divisas vía [Frankfurter](https://www.frankfurter.app/docs/) / ECB (ambas sin API key).
- `environment.yml`: entorno conda recomendado para esta carpeta.
- `requirements.txt`: mismas dependencias vía pip (si no usás conda).

Notebooks siguientes (MCP client/server, seguridad de tools, etc.) se agregan en esta misma carpeta.

## Requisitos de hardware (notebook 01)

`Qwen2.5-7B-Instruct` en precisión típica necesita aproximadamente:

- **GPU NVIDIA** con ~14–16 GB VRAM (o menos con cuantización; este notebook usa `dtype` automático / bfloat16), o
- **Apple Silicon** con suficiente memoria unificada (≥16 GB recomendado; 24+ GB más cómodo), o
- CPU (funciona, pero es lento).

La primera corrida descarga ~15 GB del modelo desde Hugging Face.

## Cómo correr el notebook 01

Con conda (recomendado):

```bash
conda env create -f clase-07-MCP/environment.yml
conda activate clase-07-mcp
jupyter notebook clase-07-MCP/01-tool-calling-review.ipynb
```

O solo con pip:

```bash
pip install -r clase-07-MCP/requirements.txt
jupyter notebook clase-07-MCP/01-tool-calling-review.ipynb
```

Opcional: `HF_TOKEN` en el entorno si tu cuenta de Hugging Face tiene rate limits estrictos (el modelo es público).

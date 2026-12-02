# Clase 6 — RAG avanzado y evaluación

## Contenido de esta carpeta

- `apunte.md`: apunte de la clase, con la teoría, referencias a cada sección del notebook y un anexo con las fuentes.
- `clase-06.ipynb`: notebook de la clase (demos ejecutables y laboratorio), con la misma numeración de secciones que el apunte.
- `img/`: figuras del apunte.
- `requirements.txt`: dependencias para correr el notebook. `ragas` y `langchain-aws` solo hacen falta para la sección complementaria 6.2.
- Para el laboratorio se usa el `dataset_evaluacion_generado.json` de la Clase 3.
- Guía para el docente: [`docente/clase-06-rag-avanzado-debugging-evaluacion/guia-docente.md`](../docente/clase-06-rag-avanzado-debugging-evaluacion/guia-docente.md).

## Cómo correr el notebook

Desde la raíz del repo (donde está el `.env` con tus credenciales, ver `.env.example`):

```bash
pip install -r clase-06-rag-avanzado-debugging-evaluacion/requirements.txt
jupyter notebook clase-06-rag-avanzado-debugging-evaluacion/clase-06.ipynb
```

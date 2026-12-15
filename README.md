# Desarrollador de Agentes de IA — Track Avanzado (Ualá)

La Inteligencia Artificial Generativa pasó de la experimentación aislada a la construcción de aplicaciones capaces de interactuar con documentos, bases de datos, APIs y sistemas corporativos. En este contexto, Ualá viene impulsando fuertemente la adopción y creación de agentes de IA como palanca estratégica para escalar procesos, automatizar tareas complejas y potenciar la toma de decisiones dentro de la organización.

Sin embargo, existe una diferencia sustancial entre desarrollar una demostración y construir un agente confiable, evaluable e integrable a los sistemas productivos de una empresa como Ualá. Los sistemas basados en modelos de lenguaje deben resolver problemas concretos relacionados con la recuperación de información, la calidad de las respuestas, la seguridad, los costos y la integración con el software existente —desafíos que se vuelven críticos cuando los agentes operan sobre datos sensibles, transacciones financieras y flujos de negocio en producción.

Este programa, desarrollado por **ITBA Educación Ejecutiva**, adapta una formación intensiva y aplicada en ingeniería de aplicaciones basadas en modelos de lenguaje, Retrieval-Augmented Generation (RAG) y workflows agénticos a los objetivos estratégicos de Ualá en materia de IA.

## A quién está dirigido

Es una versión condensada y acelerada del programa completo de 12 clases, pensada para personas que **ya programan profesionalmente y ya conocen cómo desplegar software** (APIs, contenedores, CI/CD). No se dedica tiempo a configuración de entorno básica, fundamentos de despliegue (Docker/FastAPI desde cero) ni observabilidad general de aplicaciones — todo eso se asume conocido. El tiempo liberado se usa para profundizar en los temas específicos de IA Generativa: RAG, evaluación, agentes, memoria, orquestación multi-agente y MCP.

## Objetivos del programa

- Consumir modelos de lenguaje vía API con salidas estructuradas y validadas, de forma agnóstica de proveedor.
- Diseñar e implementar un pipeline RAG completo (ingesta, recuperación, generación sustentada) y saber evaluarlo y mejorarlo.
- Diseñar workflows agénticos con herramientas, estado, memoria y orquestación multi-agente.
- Integrar servicios externos vía Model Context Protocol (MCP).
- Aplicar controles básicos de seguridad específicos de aplicaciones con LLMs (prompt injection, autorización de herramientas).

## Objetivos de formación

Se espera que los participantes puedan:

- Consumir modelos de lenguaje mediante APIs, administrando configuración, credenciales, parámetros y errores.
- Diseñar prompts y contratos de salida mediante esquemas estructurados y Pydantic.
- Seleccionar modelos según criterios de calidad, costo, latencia y privacidad.
- Construir procesos de ingesta documental, normalización, chunking y vectorización.
- Implementar sistemas de recuperación semántica con embeddings, metadata y filtros.
- Construir un pipeline RAG con respuestas sustentadas y referencias a fuentes.
- Diferenciar errores de ingesta, recuperación, construcción de contexto y generación.
- Construir conjuntos de evaluación y comparar versiones de una solución.
- Aplicar técnicas de mejora como búsqueda híbrida o reranking.
- Diseñar workflows con estado, herramientas, rutas condicionales, límites de ejecución y memoria.
- Orquestar varios agentes (supervisor/worker, planner-executor) e integrar servicios externos mediante APIs o Model Context Protocol.
- Aplicar controles básicos de seguridad sobre entradas, salidas, datos y herramientas.

## Conocimientos previos

Se requiere programación profesional en Python y experiencia previa desplegando software (APIs, contenedores, CI/CD): el programa no dedica tiempo a configuración de entorno básica, fundamentos de despliegue ni observabilidad general de aplicaciones. No es obligatorio contar con experiencia previa en Machine Learning. El programa requiere participación activa: no está diseñado como una formación exclusivamente conceptual.

## Metodología

8 clases sincrónicas virtuales de 3 horas, semanales (24 horas totales). No hay Trabajo Práctico Final Integrador formal ni checkpoints obligatorios: cada clase termina con un **espacio de consultas abierto**, donde cada participante puede traer lo que esté construyendo en su propio contexto de trabajo y consultar al docente.

El formato de cada clase sigue el mismo patrón que la versión pública del curso: un notebook con toda la teoría y los ejemplos ejecutables (demostrados en vivo por el docente), y celdas de práctica que quedan como tarea individual — no se programa en vivo durante las 3 horas.

## Stack técnico

El curso es **agnóstico de proveedor**: el objetivo es saber integrar cualquiera de los grandes proveedores de modelos, no atarse a uno solo. El código se construye contra una interfaz propia, de modo que cambiar de proveedor sea una cuestión de configuración, no de reescribir lógica.

- **Anthropic** (Claude, directo vía API o vía AWS Bedrock).
- **OpenAI** (GPT).
- **Google** (Gemini).
- **AWS Bedrock** como gateway multi-proveedor (incluye Claude, Cohere Embed, Llama, entre otros).
- **Modelos abiertos locales** (Ollama), como alternativa sin costo de API para practicar.
- **Open weights en GPU** (vLLM), para self-hosting con API OpenAI-compatible (Clase 8b).

Alcanza con **una** credencial de algún proveedor para seguir los laboratorios. Ver [.env.example](.env.example) para la configuración. Las credenciales se cargan únicamente vía variables de entorno — nunca se hardcodean ni se suben al repositorio.

## Programa

### Clase 1: Fundamentos de LLMs y consumo de APIs (comprimida)
Lo esencial para empezar a programar contra un modelo, sin repasar fundamentos de programación: qué es un LLM (tokens, contexto, generación probabilística, temperatura), criterios de selección de modelos, y consumo directo de la API (mensajes de sistema/usuario, zero-shot/few-shot, parámetros de generación, manejo de errores). Sin configuración de entorno desde cero.

### Clase 2: Salidas estructuradas, tool calling y abstracción de proveedores
JSON Schema y Pydantic, structured outputs (mecanismo nativo del proveedor), manejo de respuestas inválidas, tool calling, timeouts/reintentos/backoff, y una interfaz común (`LLMProvider`) agnóstica de proveedor.

### Clase 3: Embeddings e ingesta documental
Embeddings y similitud semántica, estrategias de chunking y solapamiento, metadata y trazabilidad, pipeline de ingesta sobre un corpus propio.

### Clase 4: Vector stores y recuperación semántica
Almacenamiento vectorial, similitud coseno, recuperación por vecinos cercanos, filtrado por metadata, comparación entre vector stores, diagnóstico de resultados irrelevantes/redundantes.

### Clase 5: Arquitectura RAG
Flujo consulta-recuperación-contexto-generación construido explícitamente, diseño del prompt con evidencia recuperada, respuestas sustentadas con citas, manejo de ausencia de evidencia.

### Clase 6: RAG avanzado, debugging y evaluación
Diagnóstico de errores por etapa (ingesta/recuperación/contexto/generación), query rewriting, context compression, multi-query retrieval, reranking. Evaluación: dataset de evaluación, hit rate/recall, fidelidad, relevancia, LLM-as-a-Judge, comparación de versiones.

### Clase 7: Agentes — workflows, herramientas, estado y memoria
Diferencia chatbot/workflow/agente, diseño de herramientas con contratos validados, rutas condicionales, límites de pasos, prevención de loops e idempotencia. **Memoria y estado**: memoria de corto vs. largo plazo, persistencia de sesión entre conversaciones, almacenes de memoria.

### Clase 8: Orquestación multi-agente, MCP, seguridad y cierre
LangGraph para workflows con estado — de un agente a varios: patrones de **orquestación multi-agente** (supervisor/worker, planner-executor). Introducción a Model Context Protocol (clientes, servidores, herramientas, recursos). Seguridad específica de LLMs: prompt injection directa e indirecta, validación de entradas/salidas, autorización de herramientas, mínimo privilegio. Cierre del programa y espacio de consultas final. Material en [`clase-08-langgraph-hitl-mcp/`](clase-08-langgraph-hitl-mcp/) (notebook + chat Streamlit con camino de nodos, estado e HITL).

### Clase 8b: Modelos open weights y serving con vLLM *(complementaria)*
Cuándo self-hostear open weights (costos, privacidad, control), break-even API vs GPU en AWS, instanciación con vLLM (Docker, `max-model-len`, KV-cache, cuantización) e integración vía API OpenAI-compatible. Default didáctico: **Qwen2.5-7B-Instruct** (tools, Apache-2.0, cabe en 24 GB). Medición y registro: `/metrics`, Prometheus y Grafana (TTFT, cola, uso de KV). Material en [`clase-08b-open-weights-vllm/`](clase-08b-open-weights-vllm/).

### Clase 8c: Mismo soporte en harness de producto *(complementaria)*
El workflow de tickets (7a) en LangGraph (08) vs la misma intención con **Claude Agent SDK**: MCP + skill + hooks. Qué se gana (prototipo, ACI de producto) y qué se pierde (FSM, HITL durable, caminos enumerables). Material en [`clase-08c-product-harness-soporte/`](clase-08c-product-harness-soporte/) (notebook + chat Streamlit).

## Cuerpo docente

**Carlos Selmo** — Ingeniero Electrónico (ITBA), Grupo de Electrónica Digital Aplicada (GEDA). Profesor adjunto en procesamiento de señales, bio-electrónica y sistemas digitales.

## Ficha técnica

- **Dictado por**: ITBA Educación Ejecutiva, para Ualá.
- **Modalidad**: Virtual (sincrónica).
- **Duración**: 24 horas (8 clases × 3 horas).
- **Cursada**: Semanal.
